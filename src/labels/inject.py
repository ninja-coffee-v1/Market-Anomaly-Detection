"""Synthetic anomaly injection into the raw order-book rows (docs/DESIGN.md).

Usage, from the repo root, once the features and natural labels have been built:
    python -m src.labels.inject --symbol BTC --replicates 10

Anomalies are injected into the raw rows (the book and flow columns), and the
features are then recomputed by the normal feature code (src.features.build).
This means an injected anomaly reaches a detector in exactly the same way as
real data does.

There are four types, each applied to one randomly chosen side unless stated:
  depth_withdrawal    levels 1-5 of one side lose a fraction of their depth for
                      10 s, after which it returns (a spoofing-style pull).
  trade_burst         extra aggressive volume on one side for 5 s.
  liquidity_collapse  the best level on both sides loses a fraction of its
                      depth for 5 s, after which it returns.
  For both depth types, what is left is rounded to the cent, as the recorder
  stores notionals, so a near-total removal empties the level and the spread
  widens, rather than a dust amount keeping the level occupied.
  price_jump          the mid-price and every level price shift by the same
                      whole number of ticks (the closest to the target log
                      return at t0), permanently from t0 to the end of the
                      recording segment. Levels keep their coin quantities.

Strengths are calibrated on the training split, against the natural quantity
each type most resembles, at its 99th, 99.9th and 99.99th percentiles
("subtle", "medium" and "strong"). "Extreme" doubles the strong magnitude (on a
log scale for ratios). For scale, the alert budget of 10 per day corresponds to
roughly the top 0.01% of seconds, which is about "strong" rarity.

  depth types   how thin the book gets relative to its own recent normal, that
                is depth / the median depth over the previous DEPTH_LOOKBACK
                rows. Raw depth changes are of no use here, because BTC's book
                naturally loses 97% or more of its top-5 depth in 1% of 10 s
                windows, whenever a large order arrives and leaves. At each
                site, the injection removes whatever fraction brings the book
                down to the target ratio.
  trade_burst   USD traded per second.
  price_jump    the absolute 1 s log return.

Sites are only drawn from artefact-free stretches. There must be no excluded
row inside the injection window or in the row after it, the window and the
following 60 s must lie within one recording segment, and the trailing 60 s
features must be available. Sites are deliberately not chosen by volatility, so
anomalies land in calm and busy periods alike. Within a replicate, sites are at
least MIN_SPACING_S apart.

The following are written under data/processed/labels/:
  {SYMBOL}_strengths.json      the calibrated magnitude for each type and strength.
  {SYMBOL}_injections.parquet  one row per injected anomaly, across all replicates.

Sensitivity sweeps (--factors)
    python -m src.labels.inject --symbol BTC --factors 0.25 0.5 1 2 4

  Instead of the named strengths, every planned injection is repeated once per
  factor, scaled relative to the pre-registered medium strength. Sizes (trade
  USD and price jumps) are multiplied by the factor, while depth targets are
  raised to the power of the factor, which scales them on a log scale (so
  factor 2 makes the book as much thinner again). Factor 1 equals medium
  exactly.

  The sites, types, sides and jump directions are the same as in the standard
  plan (the seed is the same), so recall at different factors is a paired
  comparison in which only the size of each anomaly changes. The sweep is
  written to a separate file, {SYMBOL}_injections_factors.parquet, with a
  `factor` column, so the pre-registered plan is never overwritten. Sweeps are
  intended for validation, and S1 stays defined by the medium strength
  (docs/DESIGN.md).
"""

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.features.build import N_LEVELS, TICK, load_raw
from src.ingest.load import WARMUP_ROWS, lob_view

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "data" / "processed" / "features"
OUT_DIR = ROOT / "data" / "processed" / "labels"

TYPES = ("depth_withdrawal", "trade_burst", "liquidity_collapse", "price_jump")
STRENGTHS = ("subtle", "medium", "strong", "extreme")
QUANTILES = {"subtle": 0.99, "medium": 0.999, "strong": 0.9999}
DURATION = {"depth_withdrawal": 10, "trade_burst": 5, "liquidity_collapse": 5, "price_jump": 1}
PER_DAY = 8              # Injections per day per replicate, kept sparse like real anomalies.
MIN_SPACING_S = 900      # At least 15 minutes between injections within a replicate.
POST_WINDOW = 60         # Rows after the window that must stay in the same segment.
DEPTH_LOOKBACK = 600     # Rows of history that define the book's "normal" depth.
MAX_FRACTION = 1.0       # "Extreme" may empty the levels entirely, which is a real book state.
CENT_DECIMALS = 2        # The recorder stores notionals to the cent, so injected depth is rounded the same way.
SPLIT_SEED = {"validation": 1, "test": 2}   # Fixed here, as Python's hash() changes on every run.


def _depth_cols(typ: str, side: str) -> list[str]:
    sides = ("bids", "asks") if side == "both" else (side,)
    levels = range(5) if typ == "depth_withdrawal" else range(1)
    return [f"{s}_notional_{k}" for s in sides for k in levels]


# ---------------------------------------------------------------- calibration

def calibrate(train: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Return the magnitude for each type and strength, from natural extremes in
    the training split.

    Depth types return a target ratio (depth / the recent median depth), and the
    other types return a size (USD per second, or a log return).
    """
    def relative_depth(depth: pd.Series) -> pd.Series:
        normal = depth.shift(1).rolling(DEPTH_LOOKBACK, min_periods=DEPTH_LOOKBACK // 2).median()
        return (depth / normal).where(train["score_point"])

    total5, imb5 = train["f_depth_l5_usd"], train["f_imbalance_l5"]
    bid5, ask5 = total5 * (1 + imb5) / 2, total5 * (1 - imb5) / 2
    pts = train["score_point"]
    natural = {
        # Each entry is (sample, tail), with "low" for thinness ratios and "high" for sizes.
        "depth_withdrawal": (pd.concat([relative_depth(bid5), relative_depth(ask5)]), "low"),
        "trade_burst": (train.loc[pts, "f_trade_usd"], "high"),
        "liquidity_collapse": (relative_depth(train["f_depth_l0_usd"]), "low"),
        "price_jump": (train.loc[pts, "f_ret_1s"].abs(), "high"),
    }
    out = {}
    for typ, (x, tail) in natural.items():
        x = x.replace([np.inf, -np.inf], np.nan).dropna()
        m = {name: float(x.quantile(1 - q if tail == "low" else q)) for name, q in QUANTILES.items()}
        m["extreme"] = m["strong"] ** 2 if tail == "low" else 2 * m["strong"]
        out[typ] = m
    return out


def removal_fraction(raw: pd.DataFrame, pos: int, typ: str, side: str, target_ratio: float) -> float:
    """Return the fraction of the current depth to remove so that the depth
    becomes target_ratio x its recent median."""
    cols = _depth_cols(typ, side)
    depth = raw[cols].sum(axis=1).to_numpy()
    normal = np.median(depth[max(0, pos - DEPTH_LOOKBACK):pos])
    if depth[pos] <= 0:
        return 0.0
    return float(np.clip(1 - target_ratio * normal / depth[pos], 0.0, MAX_FRACTION))


# ---------------------------------------------------------------- site selection

def candidate_sites(raw: pd.DataFrame, split_mask: np.ndarray, duration: int) -> np.ndarray:
    """Return the positions where an injection of `duration` rows, plus the row
    where the book is restored, would be clean."""
    n = len(raw)
    rsr = raw["rows_since_restart"].to_numpy()
    bad = raw["exclude"].to_numpy().astype(int)
    span = duration + 1
    # The number of excluded rows in [i, i + span).
    csum = np.concatenate([[0], np.cumsum(bad)])
    idx = np.arange(n - span - POST_WINDOW)
    excluded_inside = csum[idx + span] - csum[idx]
    same_segment = rsr[idx + span + POST_WINDOW - 1] == rsr[idx] + span + POST_WINDOW - 1
    ok = (excluded_inside == 0) & same_segment & (rsr[idx] >= WARMUP_ROWS + 61) & split_mask[idx]
    return idx[ok]


def draw_sites(rng, candidates: np.ndarray, n_sites: int, src_row: np.ndarray) -> list[int]:
    chosen: list[int] = []
    for pos in rng.permutation(candidates):
        if all(abs(src_row[pos] - src_row[c]) >= MIN_SPACING_S for c in chosen):
            chosen.append(int(pos))
            if len(chosen) == n_sites:
                break
    return sorted(chosen)


def plan_injections(raw: pd.DataFrame, split: pd.Series, split_name: str, replicate: int,
                    strengths: dict, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng([seed, replicate, SPLIT_SEED[split_name]])
    mask = (split == split_name).to_numpy()
    days = mask.sum() / 86_400
    n_sites = int(round(PER_DAY * days))
    combos = [(t, s) for t in TYPES for s in STRENGTHS]
    plan = [combos[i % len(combos)] for i in range(n_sites)]
    rng.shuffle(plan)
    # The longest duration is used for site cleanliness, so that any type fits any site.
    sites = draw_sites(rng, candidate_sites(raw, mask, max(DURATION.values())), n_sites,
                       raw["src_row"].to_numpy())
    rows = []
    for pos, (typ, strength) in zip(sites, plan):
        side = str(rng.choice(["bids", "asks"])) if typ != "liquidity_collapse" else "both"
        target = strengths[typ][strength]
        if typ in ("depth_withdrawal", "liquidity_collapse"):
            magnitude = removal_fraction(raw, pos, typ, side, target)   # The fraction removed at this site.
        else:
            magnitude = target
        rows.append({
            "replicate": replicate, "split": split_name, "type": typ, "strength": strength,
            "start_src_row": int(raw["src_row"].iat[pos]), "n_rows": DURATION[typ], "side": side,
            "sign": int(rng.choice([-1, 1])) if typ == "price_jump" else 0,
            "target": target, "magnitude": magnitude,
        })
    return pd.DataFrame(rows)


def factor_target(strengths: dict, typ: str, factor: float) -> float:
    """Return the target for `typ` at `factor` x the medium strength, on a log
    scale for depth ratios."""
    medium = strengths[typ]["medium"]
    return medium ** factor if typ in ("depth_withdrawal", "liquidity_collapse") else medium * factor


def scale_plan(raw: pd.DataFrame, plan: pd.DataFrame, strengths: dict, factors: list[float]) -> pd.DataFrame:
    """Repeat every planned injection once per factor, keeping the sites, sides
    and signs unchanged."""
    pos_of = pd.Series(np.arange(len(raw)), index=raw["src_row"].to_numpy())
    out = []
    for f in factors:
        p = plan.copy()
        p["factor"] = f
        p["strength"] = f"x{f:g}"
        p["target"] = [factor_target(strengths, t, f) for t in p["type"]]
        p["magnitude"] = [
            removal_fraction(raw, int(pos_of[r.start_src_row]), r.type, r.side, r.target)
            if r.type in ("depth_withdrawal", "liquidity_collapse") else r.target
            for r in p.itertuples()
        ]
        out.append(p)
    return pd.concat(out, ignore_index=True)

def jump_ticks(mid: float, sign: int, log_jump: float, tick: float) -> int:
    """Return the signed whole number of ticks closest to a log jump of
    sign * log_jump at `mid`, with a minimum of 1 tick."""
    return sign * max(1, int(round(abs(mid * np.expm1(sign * log_jump)) / tick)))


def shift_prices(out: pd.DataFrame, rows: pd.Index, shift: float) -> None:
    """Move the mid and every level price in `rows` by `shift`, in place. The
    shift is in USD and must be a whole number of ticks.

    The book keeps its shape. Each level's distance is recomputed so that its
    price moves by exactly `shift` and stays on the tick grid, and each level
    keeps its coin quantity, so its USD notional scales with the price. The
    quoted spread is unchanged."""
    mid = out.loc[rows, "midpoint"].to_numpy()[:, None]
    new_mid = mid + shift
    for side in ("bids", "asks"):
        dcols = [f"{side}_distance_{k}" for k in range(N_LEVELS)]
        ncols = [f"{side}_notional_{k}" for k in range(N_LEVELS)]
        price = mid * (1 + out.loc[rows, dcols].to_numpy())
        new_price = price + shift
        out.loc[rows, dcols] = new_price / new_mid - 1
        out.loc[rows, ncols] = out.loc[rows, ncols].to_numpy() * (new_price / price)
    out.loc[rows, "midpoint"] = new_mid[:, 0]


def apply_injections(raw: pd.DataFrame, log: pd.DataFrame, tick: float) -> pd.DataFrame:
    """Return a copy of `raw` (one coin, in recording order) with the injections
    in `log` applied."""
    out = raw.copy()
    pos_of = pd.Series(np.arange(len(out)), index=out["src_row"].to_numpy())
    rsr = out["rows_since_restart"].to_numpy()
    for inj in log.itertuples():
        t0 = int(pos_of[inj.start_src_row])
        rows = slice(t0, t0 + inj.n_rows)
        if inj.type in ("depth_withdrawal", "liquidity_collapse"):
            cols = _depth_cols(inj.type, inj.side)
            before = out.loc[out.index[rows], cols].to_numpy()
            # What is left is rounded to the cent, as the recorder stores notionals. A near-total
            # removal therefore empties the level (less than half a cent becomes 0), so the spread
            # widens as it would in a real collapse, rather than a dust amount keeping the level
            # occupied (NOTES.md Step 23).
            after = np.round(before * (1 - inj.magnitude), CENT_DECIMALS)
            removed = before - after
            out.loc[out.index[rows], cols] = after
            out.loc[out.index[t0], "cancel_usd"] += removed[0].sum()               # The depth is pulled.
            out.loc[out.index[t0 + inj.n_rows], "limit_usd"] += removed[-1].sum()  # The depth returns.
        elif inj.type == "trade_burst":
            col = "buys" if inj.side == "asks" else "sells"   # Hitting the asks means buying.
            out.loc[out.index[rows], col] += inj.magnitude
        elif inj.type == "price_jump":
            # Shift by whole ticks from t0 to the end of this recording segment.
            end = t0 + 1
            while end < len(out) and rsr[end] == rsr[end - 1] + 1:
                end += 1
            k = jump_ticks(out["midpoint"].iat[t0], inj.sign, inj.magnitude, tick)
            shift_prices(out, out.index[t0:end], k * tick)
    return out


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--symbol", default="BTC")
    parser.add_argument("--replicates", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20210407)
    parser.add_argument("--factors", type=float, nargs="+", metavar="F",
                        help="sensitivity sweep: scale every injection to F x the medium strength "
                             "(same sites as the standard plan); writes a separate file")
    args = parser.parse_args()

    con = duckdb.connect()
    feats_path = (FEATURES / f"{args.symbol}.parquet").as_posix()
    train = con.execute(f"SELECT * FROM '{feats_path}' WHERE split = 'train' ORDER BY src_row").df()
    strengths = calibrate(train)
    del train

    lob_view(con)
    raw = load_raw(con, args.symbol)
    split = con.execute(f"SELECT split FROM '{feats_path}' ORDER BY src_row").df()["split"]

    logs = [plan_injections(raw, split, s, r, strengths, args.seed)
            for r in range(args.replicates) for s in ("validation", "test")]
    log = pd.concat(logs, ignore_index=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.factors:
        swept = scale_plan(raw, log, strengths, args.factors)
        path = OUT_DIR / f"{args.symbol}_injections_factors.parquet"
        con.register("swept", swept)
        con.execute(f"COPY swept TO '{path.as_posix()}' (FORMAT parquet)")
        print(f"{args.symbol}: sensitivity sweep relative to the medium strength (calibrated on train)")
        for typ in TYPES:
            print(f"  {typ:<19} " + "  ".join(f"x{f:g} {factor_target(strengths, typ, f):.4g}" for f in args.factors))
        print(f"injections: {len(log):,} sites x {len(args.factors)} factors = {len(swept):,} rows")
        print(f"[done] {path.relative_to(ROOT)} (standard plan left unchanged)")
        return
    (OUT_DIR / f"{args.symbol}_strengths.json").write_text(json.dumps(
        {"symbol": args.symbol, "calibrated_on": "train", "quantiles": QUANTILES, "magnitudes": strengths,
         "units": {"depth_withdrawal": "target top-5 depth (one side) / its median over the previous 600 s",
                   "trade_burst": "USD added per second", "liquidity_collapse":
                   "target best-level depth (both sides) / its median over the previous 600 s",
                   "price_jump": "log return"}},
        indent=2))
    con.register("log", log)
    con.execute(f"COPY log TO '{(OUT_DIR / f'{args.symbol}_injections.parquet').as_posix()}' (FORMAT parquet)")

    print(f"{args.symbol}: strengths calibrated on train")
    for typ, m in strengths.items():
        print(f"  {typ:<19} " + "  ".join(f"{k} {v:.4g}" for k, v in m.items()))
    print(f"injections: {len(log):,} over {args.replicates} replicates "
          f"({log.groupby('split').size().to_dict()})")
    print(f"[done] {OUT_DIR.relative_to(ROOT)}/{args.symbol}_injections.parquet, {args.symbol}_strengths.json")


if __name__ == "__main__":
    main()
