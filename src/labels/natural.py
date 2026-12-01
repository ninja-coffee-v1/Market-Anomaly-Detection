"""Natural volatility-burst labels, with thresholds fitted on the training split only.

Usage, from the repo root, after `python -m src.features.build --symbol BTC`:
    python -m src.labels.natural --symbol BTC

A volatility burst at horizon h is a second t whose forward realised volatility
over (t, t + h] is in the top 1% of the training split (docs/DESIGN.md). The
threshold is then frozen and applied unchanged to validation and test.

The following are written under data/processed/labels/:
  {SYMBOL}_thresholds.json   the thresholds per horizon, and the burst rates per split.
  {SYMBOL}_natural.parquet   src_row, y_burst_{h} and burst_onset_{h}.

burst_onset_h marks the first second of each burst episode, which is a burst
second whose previous score point (in the same recording segment) was not a
burst. Lead times are measured to these onsets.
"""

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "data" / "processed" / "features"
OUT_DIR = ROOT / "data" / "processed" / "labels"
HORIZONS = (10, 30, 60)
BURST_QUANTILE = 0.99


def fit_thresholds(feats: pd.DataFrame) -> dict[int, float]:
    train = feats[(feats["split"] == "train") & feats["score_point"]]
    return {h: float(train[f"y_rv_fwd_{h}"].quantile(BURST_QUANTILE)) for h in HORIZONS}


def label(feats: pd.DataFrame, thresholds: dict[int, float]) -> pd.DataFrame:
    out = pd.DataFrame({"src_row": feats["src_row"]})
    pts = feats["score_point"].to_numpy()
    rsr = feats["rows_since_restart"].to_numpy()
    for h, thr in thresholds.items():
        y = feats[f"y_rv_fwd_{h}"].to_numpy()
        burst = pts & (y > thr)          # NaN labels compare as False, so are never bursts.
        out[f"y_burst_{h}"] = burst
        # The previous score point, carried over excluded rows and reset at each gap.
        prev = pd.Series(np.where(pts, burst, np.nan)).shift(1)
        prev[rsr == 0] = 0.0
        prev = prev.ffill().fillna(0).astype(bool).to_numpy()
        out[f"burst_onset_{h}"] = burst & ~prev
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--symbol", default="BTC")
    args = parser.parse_args()

    con = duckdb.connect()
    cols = ", ".join(["src_row", "split", "score_point", "rows_since_restart"] + [f"y_rv_fwd_{h}" for h in HORIZONS])
    feats = con.execute(
        f"SELECT {cols} FROM '{(FEATURES / f'{args.symbol}.parquet').as_posix()}' ORDER BY src_row"
    ).df()

    thresholds = fit_thresholds(feats)
    labels = label(feats, thresholds)

    summary = {"symbol": args.symbol, "quantile": BURST_QUANTILE, "fitted_on": "train",
               "thresholds": {str(h): t for h, t in thresholds.items()}, "rates": {}}
    print(f"{args.symbol}: burst thresholds fitted on train (top {100 * (1 - BURST_QUANTILE):.0f}%)")
    for h, thr in thresholds.items():
        print(f"  {h:>2} s: threshold {thr:.3e}")
    for split in ("train", "validation", "test"):
        m = (feats["split"] == split) & feats["score_point"] & feats[f"y_rv_fwd_30"].notna()
        rate = labels.loc[m, "y_burst_30"].mean()
        onsets = int(labels.loc[feats["split"] == split, "burst_onset_30"].sum())
        days = m.sum() / 86_400
        summary["rates"][split] = {"burst_rate_30": float(rate), "onsets_30": onsets}
        print(f"  {split:<10} 30 s burst rate {100 * rate:.2f}% of score points, "
              f"{onsets:,} burst episodes ({onsets / days:.0f} per day of score points)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{args.symbol}_thresholds.json").write_text(json.dumps(summary, indent=2))
    con.register("labels", labels)
    con.execute(f"COPY labels TO '{(OUT_DIR / f'{args.symbol}_natural.parquet').as_posix()}' (FORMAT parquet)")
    print(f"[done] {OUT_DIR.relative_to(ROOT)}/{args.symbol}_natural.parquet, {args.symbol}_thresholds.json")


if __name__ == "__main__":
    main()
