"""Builds the per-second features and forward-looking labels for one coin.

Usage, from the repo root:
    python -m src.features.build --symbol BTC

This writes data/processed/features/{SYMBOL}.parquet, with one row per snapshot:

  f_*    features, which only use rows at or before t.
  y_*    labels, which only use rows after t and are never model inputs.
  other  bookkeeping: the time, split, flags and validity.

The rules below come from docs/DESIGN.md ("No lookahead"):
  * A trailing window never reaches across a recording gap or into a restart
    warm-up. The feature is NaN instead.
  * Stall copies (`repeated` rows) are neutralised. Their copied flows are set
    to zero, and their book state, which is already a copy of the last real
    snapshot, is kept. Window totals stay correct because the catch-up row
    after a stall carries the stall's real trades.
  * Excluded rows (`exclude`) are kept so that windows stay contiguous, but
    they must not be scored or evaluated, which is what `score_point` is for.
"""

import argparse
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.ingest.load import WARMUP_ROWS, lob_view

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "processed" / "features"

TICK = {"BTC": 0.01, "ETH": 0.01, "ADA": 0.0001}
N_LEVELS = 15
WINDOWS = (10, 30, 60)    # Trailing feature windows, in rows (seconds).
HORIZONS = (10, 30, 60)   # Forward label horizons, of which 30 s is the main one.
# Each split is [start, end) in UTC, as set in docs/DESIGN.md.
SPLITS = (
    ("train", "2021-04-07", "2021-04-14"),
    ("validation", "2021-04-14", "2021-04-16"),
    ("test", "2021-04-16", "2021-04-20"),
)
FLOW_COLS = ["buys", "sells", "limit_usd", "cancel_usd"]


def load_raw(con: duckdb.DuckDBPyConnection, symbol: str) -> pd.DataFrame:
    """Return one coin's rows in recording order, with the per-level book columns."""
    levels = range(N_LEVELS)
    book_cols = ", ".join(
        f"{side}_{kind}_{k}" for side in ("bids", "asks") for kind in ("distance", "notional") for k in levels
    )
    total = lambda kind: " + ".join(f"{side}_{kind}_notional_{k}" for side in ("bids", "asks") for k in levels)
    return con.execute(
        f"""
        SELECT src_row, system_time, midpoint, spread, buys, sells,
               {total('limit')} AS limit_usd, {total('cancel')} AS cancel_usd,
               {book_cols},
               rows_since_restart, warmup, repeated, exclude, secs_since_4h
        FROM lob WHERE symbol = ? ORDER BY src_row
        """,
        [symbol],
    ).df()


def _level_arrays(raw: pd.DataFrame, side: str, tick: float):
    """Return the prices (in ticks), USD notionals and coin quantities, each with
    shape (n_rows, 15)."""
    mid = raw["midpoint"].to_numpy()[:, None]
    dist = raw[[f"{side}_distance_{k}" for k in range(N_LEVELS)]].to_numpy()
    notional = raw[[f"{side}_notional_{k}" for k in range(N_LEVELS)]].to_numpy()
    price = mid * (1 + dist)
    return np.rint(price / tick).astype(np.int64), notional, notional / price


def _ofi(px: np.ndarray, qty: np.ndarray, side: str) -> np.ndarray:
    """Return the order-flow imbalance per level (Cont, Kukanov & Stoikov 2014),
    in coins.

    On the bid side, the contribution is +q_t if the bid price rose or held, and
    -q_{t-1} if it fell or held. The ask side is the mirror image. A positive
    value means net buying pressure.
    """
    p_prev, q_prev = np.roll(px, 1, axis=0), np.roll(qty, 1, axis=0)
    if side == "bids":
        e = (px >= p_prev) * qty - (px <= p_prev) * q_prev
    else:
        e = (px >= p_prev) * q_prev - (px <= p_prev) * qty
    e[0] = np.nan
    return e


def _first_nonempty(px: np.ndarray, notional: np.ndarray) -> np.ndarray:
    """Return the price, in ticks, of the first level with orders resting on it,
    or NaN if there is none."""
    has = notional > 0
    idx = has.argmax(axis=1)
    out = px[np.arange(len(px)), idx].astype(float)
    out[~has.any(axis=1)] = np.nan
    return out


def compute_features(raw: pd.DataFrame, tick: float) -> pd.DataFrame:
    """Return the features and labels for the raw rows of a single coin, which
    must be in recording order."""
    raw = raw.reset_index(drop=True)   # Positional, as the rolling Series below are 0-indexed.
    raw.loc[raw["repeated"], FLOW_COLS] = 0.0   # Neutralise the stall copies.
    rsr = raw["rows_since_restart"].to_numpy()
    seg_start = rsr == 0                        # The first row after a gap has no previous row.

    out = pd.DataFrame({
        "src_row": raw["src_row"], "system_time": raw["system_time"],
        "rows_since_restart": rsr, "warmup": raw["warmup"], "repeated": raw["repeated"],
        "exclude": raw["exclude"], "secs_since_4h": raw["secs_since_4h"],
    })
    out["score_point"] = ~raw["exclude"].to_numpy()
    t = out["system_time"]
    out["split"] = None
    for name, start, end in SPLITS:
        out.loc[(t >= pd.Timestamp(start, tz="UTC")) & (t < pd.Timestamp(end, tz="UTC")), "split"] = name

    # ---- Point features: the state at t, or the change from t-1 to t. ----
    bid_px, bid_usd, bid_q = _level_arrays(raw, "bids", tick)
    ask_px, ask_usd, ask_q = _level_arrays(raw, "asks", tick)
    mid = raw["midpoint"].to_numpy()
    out["mid"] = mid    # Bookkeeping only, as the price level is non-stationary and so not a feature.

    log_mid = np.log(mid)
    ret = np.diff(log_mid, prepend=np.nan)
    ret[seg_start] = np.nan
    out["f_ret_1s"] = ret
    out["f_spread_ticks"] = raw["spread"].to_numpy() / tick
    out["f_eff_spread_ticks"] = _first_nonempty(ask_px, ask_usd) - _first_nonempty(bid_px, bid_usd)
    out["f_best_level_empty"] = ((bid_usd[:, 0] == 0) | (ask_usd[:, 0] == 0)).astype(float)

    for name, k in (("l0", 1), ("l5", 5), ("l15", 15)):
        b, a = bid_usd[:, :k].sum(axis=1), ask_usd[:, :k].sum(axis=1)
        out[f"f_depth_{name}_usd"] = b + a
        out[f"f_imbalance_{name}"] = np.divide(b - a, b + a, out=np.full_like(b, np.nan), where=(b + a) > 0)

    ofi = _ofi(bid_px, bid_q, "bids") + _ofi(ask_px, ask_q, "asks")   # In coins, per level.
    ofi[seg_start] = np.nan
    out["f_ofi_l0"] = ofi[:, 0] * mid           # In USD, so that it is comparable across coins.
    out["f_ofi_l5"] = ofi[:, :5].sum(axis=1) * mid

    buys, sells = raw["buys"].to_numpy(), raw["sells"].to_numpy()
    out["f_trade_usd"] = buys + sells
    out["f_cancel_usd"] = raw["cancel_usd"].to_numpy()
    out["f_limit_usd"] = raw["limit_usd"].to_numpy()

    # ---- Trailing-window features. ----
    def roll(x, w):
        return pd.Series(x).rolling(w, min_periods=w)

    for w in WINDOWS:
        out[f"f_rv_{w}"] = np.sqrt(roll(ret**2, w).sum())
    for w in (10, 30):
        out[f"f_ofi_l0_{w}"] = roll(out["f_ofi_l0"], w).sum()
        out[f"f_ofi_l5_{w}"] = roll(out["f_ofi_l5"], w).sum()
        b, s = roll(buys, w).sum(), roll(sells, w).sum()
        out[f"f_trade_imb_{w}"] = (b - s) / (b + s).where(b + s > 0)
    for w in (10, 60):
        out[f"f_trade_usd_{w}"] = roll(buys + sells, w).sum()
    out["f_cancel_usd_10"] = roll(out["f_cancel_usd"], 10).sum()
    out["f_limit_usd_10"] = roll(out["f_limit_usd"], 10).sum()
    tr = roll(buys + sells, 60)
    out["f_fano_trades_60"] = tr.var() / tr.mean().where(tr.mean() > 0)   # A measure of burstiness.
    depth5_b, depth5_a = bid_usd[:, :5].sum(axis=1), ask_usd[:, :5].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["f_depth5_bid_chg_10"] = np.log(depth5_b / np.roll(depth5_b, 10))
        out["f_depth5_ask_chg_10"] = np.log(depth5_a / np.roll(depth5_a, 10))
    out["stale_rows_60"] = roll(raw["repeated"].astype(float), 60).sum()   # A diagnostic, not a feature.

    # A trailing window of w rows ending at t is only valid if all w rows (and,
    # for differenced features, the row before the first) are past the warm-up.
    lookback = {c: int(c.rsplit("_", 1)[1]) for c in out.columns
                if c.startswith("f_") and c.rsplit("_", 1)[1].isdigit() and c != "f_ret_1s"}
    lookback.update({"f_depth5_bid_chg_10": 11, "f_depth5_ask_chg_10": 11, "stale_rows_60": 60})
    for col, w in lookback.items():
        out.loc[rsr < WARMUP_ROWS + w, col] = np.nan
    point_cols = [c for c in out.columns if c.startswith("f_") and c not in lookback]
    out.loc[rsr < WARMUP_ROWS, point_cols] = np.nan

    # ---- Forward labels over (t, t + h]. ----
    r2_cum = np.nancumsum(np.nan_to_num(ret) ** 2)
    rsr_s = pd.Series(rsr)
    for h in HORIZONS:
        same_segment = (rsr_s.shift(-h) == rsr_s + h).to_numpy()   # No gap inside (t, t + h].
        rv = np.sqrt(np.clip(pd.Series(r2_cum).shift(-h).to_numpy() - r2_cum, 0, None))
        move = pd.Series(log_mid).shift(-h).to_numpy() - log_mid
        out[f"y_rv_fwd_{h}"] = np.where(same_segment, rv, np.nan)
        out[f"y_ret_fwd_{h}"] = np.where(same_segment, move, np.nan)

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--symbol", default="BTC", choices=sorted(TICK))
    args = parser.parse_args()

    t0 = time.perf_counter()
    con = duckdb.connect()
    lob_view(con)
    raw = load_raw(con, args.symbol)
    feats = compute_features(raw, TICK[args.symbol])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{args.symbol}.parquet"
    con.register("feats", feats)
    con.execute(f"COPY feats TO '{path.as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
    n_f = sum(c.startswith("f_") for c in feats.columns)
    n_y = sum(c.startswith("y_") for c in feats.columns)
    print(f"[done] {args.symbol}: {len(feats):,} rows, {n_f} features, {n_y} labels -> {path} "
          f"({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
