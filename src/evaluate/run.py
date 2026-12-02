"""Evaluates detectors with the fixed harness (docs/DESIGN.md, "Evaluation").

Usage, from the repo root, once the features, natural labels and injections exist:
    python -m src.evaluate.run --symbol BTC                       # validation, all baselines
    python -m src.evaluate.run --symbol BTC --detectors recent_vol max_abs_z
    python -m src.evaluate.run --symbol BTC --factors             # adds the strength sweep (validation)
    python -m src.evaluate.run --symbol BTC --factors --workers 4 # the same results, using 4 processes
    python -m src.evaluate.run --symbol BTC --detectors robust_z_60m --tag zmad   # its own output file
    python -m src.evaluate.run --symbol BTC --split test --final  # once only, for the final results

For every detector, the run does the following:
  1. fits it on the training score points;
  2. sets the alert threshold on the uninjected validation split (10 alerts per
     day, with a 30 s refractory period) and freezes it;
  3. evaluates natural events on the chosen split: the lift with a 1-hour
     block-bootstrap interval (on test, with and without 18 April), paired lift
     differences against each baseline, the lead time to burst onsets, and the
     direction at alerts;
  4. checks F3, which asks whether alerts cluster on recording-artefact markers;
  5. evaluates synthetic injections. Each replicate is applied to the raw rows,
     the features are rebuilt by the normal feature code, and the frozen
     threshold is applied, giving recall by strength and type, precision and F1;
  6. measures speed as the p50 and p99 time to score one snapshot, replaying
     the raw rows it needs (feature computation included).

The test split is only used once. `--split test` needs `--final`, refuses to
run with uncommitted changes under src/ or docs/, and records every use in
reports/eval/TEST_USES.log.

The run writes reports/eval/{SYMBOL}_{split}.json, or {SYMBOL}_{split}_{TAG}.json
with --tag so that runs do not overwrite each other, and prints a summary.
"""

import argparse
import json
import subprocess
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.evaluate import harness as H
from src.evaluate.detectors import BASELINES, DETECTORS
from src.features.build import TICK, compute_features, load_raw
from src.ingest.load import WARMUP_ROWS, lob_view
from src.labels.inject import STRENGTHS, TYPES, apply_injections

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "data" / "processed" / "features"
LABELS = ROOT / "data" / "processed" / "labels"
OUT_DIR = ROOT / "reports" / "eval"
CRASH_DAY = "2021-04-18"
TIMING_N = 1000
FEATURE_LOOKBACK = 61     # The longest trailing feature window, plus the row before it.
RESCORE_RTOL = 1e-9       # Feature differences below this x the column maximum are treated as rounding noise.


def load(con: duckdb.DuckDBPyConnection, symbol: str) -> pd.DataFrame:
    feats = con.execute(f"SELECT * FROM '{(FEATURES / f'{symbol}.parquet').as_posix()}' ORDER BY src_row").df()
    nat = con.execute(f"SELECT * FROM '{(LABELS / f'{symbol}_natural.parquet').as_posix()}' ORDER BY src_row").df()
    assert (feats["src_row"].to_numpy() == nat["src_row"].to_numpy()).all()
    feats["y_burst_30"] = nat["y_burst_30"].to_numpy()
    feats["burst_onset_30"] = nat["burst_onset_30"].to_numpy()
    return feats


def seconds(ts: pd.Series) -> np.ndarray:
    return (ts.dt.tz_convert("UTC") - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy()


def score_from(det, feats: pd.DataFrame, first: int) -> np.ndarray:
    """Return the scores for rows >= first, with NaN before them. Detectors are
    causal (which is tested), so scoring from `history` rows earlier gives the
    same values as scoring the whole recording, and is much faster for rolling
    models."""
    lo = max(0, first - det.history)
    out = np.full(len(feats), np.nan)
    out[lo:] = det.score(feats.iloc[lo:])
    return out


def changed_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the rows where any column of `b` differs from `a` by more than
    RESCORE_RTOL x that column's largest finite |value| in `a`, or where the
    NaN or inf status differs.

    pandas computes rolling sums with a running total, so adding and later
    removing an injected value leaves last-digit noise in every later window.
    That noise scales with the size of the column rather than with each value
    (OFI sums near zero have a per-value relative noise of up to 4e-6), which
    is why the tolerance is set per column. On BTC validation the noise was
    measured at no more than 1.3e-11 x the column maximum (NOTES.md Step 20)."""
    fin_a, fin_b = np.isfinite(a), np.isfinite(b)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # All-NaN columns are expected here.
        scale = np.nan_to_num(np.nanmax(np.where(fin_a, np.abs(a), np.nan), axis=0), nan=0.0)
    with np.errstate(invalid="ignore"):
        close = ((a == b) | (np.isnan(a) & np.isnan(b))
                 | (fin_a & fin_b & (np.abs(a - b) <= RESCORE_RTOL * scale)))
    return np.flatnonzero(~close.all(axis=1))


def rescore_changed(det, base: np.ndarray, feats: pd.DataFrame, injected: pd.DataFrame) -> np.ndarray:
    """Return the scores on `injected`, recomputing only what the injection can
    change.

    Detectors are causal with bounded memory, so the score of row j only uses
    rows j - history to j. Therefore only rows within `history` after a row
    whose features changed (see changed_rows) can differ, and the uninjected
    score `base` is reused everywhere else. The resulting alerts match those
    from full rescoring (NOTES.md Steps 19 and 20)."""
    cols = [c for c in feats.columns if c.startswith("f_")]
    changed = changed_rows(feats[cols].to_numpy(dtype=float), injected[cols].to_numpy(dtype=float))
    out = base.copy()
    if len(changed) == 0:
        return out
    # Merge the overlapping [c, c + history] intervals, so each stretch is scored once.
    starts, ends = [changed[0]], [changed[0] + det.history]
    for c in changed[1:]:
        if c <= ends[-1] + 1:
            ends[-1] = max(ends[-1], c + det.history)
        else:
            starts.append(c); ends.append(c + det.history)
    for lo, hi in zip(starts, ends):
        hi = min(hi, len(out) - 1)
        lo0 = max(0, lo - det.history)
        out[lo:hi + 1] = det.score(injected.iloc[lo0:hi + 1])[lo - lo0:]
    return out


def guard_test(args) -> None:
    if not args.final:
        raise SystemExit("The test split is used once, for the final results. Re-run with --final.")
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "docs"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        raise SystemExit(f"Commit src/ and docs/ first, so the test results map to a commit:\n{dirty}")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "TEST_USES.log", "a") as f:
        f.write(f"{datetime.now(timezone.utc).isoformat()}  {head}  {args.symbol}  {' '.join(args.detectors)}\n")


# ---------------------------------------------------------------- natural events

def natural(feats, t, eval_mask, alerts, periods):
    labelled = feats["score_point"].to_numpy() & feats["y_rv_fwd_30"].notna().to_numpy()
    burst = feats["y_burst_30"].to_numpy()
    onset = feats["burst_onset_30"].to_numpy()
    is_alert = np.zeros(len(feats), dtype=bool)
    is_alert[alerts] = True
    out, hours = {}, {}
    for name, pmask in periods.items():
        m = eval_mask & pmask
        # The bootstrap blocks are the clock hours with any row in the period, the same for every detector.
        hours[name] = H.hour_table(t[m], labelled[m], burst[m], is_alert[m])
        a_in = alerts[m[alerts]]
        out[name] = {
            "lift": H.lift(hours[name]),
            "lead_time": H.lead_summary(H.lead_times(t[a_in], t[onset & m])),
        }
    # Direction is exploratory, comparing alert moments with all labelled moments of the split.
    fwd = feats["y_ret_fwd_30"].to_numpy()
    every = np.flatnonzero(labelled & eval_mask)
    out["direction"] = {
        rule: {"at_alerts": H.direction_hits(feats[col].to_numpy(), fwd, alerts),
               "all_moments": H.direction_hits(feats[col].to_numpy(), fwd, every)}
        for rule, col in (("imbalance_l0_sign", "f_imbalance_l0"), ("trade_imb_10_sign", "f_trade_imb_10"))
    }
    return out, hours


# ---------------------------------------------------------------- synthetic

_STATE: dict = {}   # What one injected copy needs. It is set once per worker process.


def _set_state(state: dict) -> None:
    _STATE.clear()
    _STATE.update(state)


def _one_copy(lg: pd.DataFrame) -> tuple[dict, float]:
    """Inject one copy, rebuild its features and apply each frozen threshold.

    Returns {detector: (detected per injection, alerts, true alerts)} and the
    time taken in seconds."""
    s = _STATE
    t0 = time.perf_counter()
    fi = compute_features(apply_injections(s["raw"], lg, s["tick"]), s["tick"])
    res = {}
    for name, det in s["dets"].items():
        scores = rescore_changed(det, s["base_scores"][name], s["feats"], fi)
        alerts = H.alert_rows(scores, s["valid"], s["t"], s["thresholds"][name])
        detected, true_alert = H.match_injections(s["src_row"][alerts], lg)
        res[name] = (detected, len(alerts), int(true_alert.sum()))
    return res, time.perf_counter() - t0


def synthetic(raw, feats, t, eval_mask, tick, dets, thresholds, base_scores, log, group_col, workers=1):
    """Return the recall per (group, type) and the precision per detector, over
    all replicates in `log`.

    Injection only changes book and flow columns, never the artefact flags, so
    the scorable rows are the same as in the uninjected data. Scores are only
    recomputed where an injection can change them (see rescore_changed). With
    workers > 1, the injected copies run in separate processes, and the results
    are combined in the same sorted order as a serial run, so the output is
    identical (this was checked, NOTES.md Step 20)."""
    # Workers only compare the f_ columns (rescore_changed), so only those are sent. Sending the whole
    # table, text columns included, once failed to reach a worker intact (NOTES.md Step 23).
    f_cols = [c for c in feats.columns if c.startswith("f_")]
    state = {"raw": raw, "feats": feats[f_cols], "t": t, "tick": tick, "dets": dets, "thresholds": thresholds,
             "base_scores": base_scores, "src_row": feats["src_row"].to_numpy(),
             "valid": feats["score_point"].to_numpy() & eval_mask}
    keys = ["replicate"] + (["factor"] if "factor" in log.columns else [])
    groups = list(log.groupby(keys, sort=True))
    results = {}
    if workers > 1:
        with ProcessPoolExecutor(workers, initializer=_set_state, initargs=(state,)) as pool:
            futures = {pool.submit(_one_copy, lg): key for key, lg in groups}
            for done, fut in enumerate(as_completed(futures), 1):
                results[futures[fut]] = fut.result()
                print(f"  synthetic {futures[fut]}: {done}/{len(groups)} copies "
                      f"({results[futures[fut]][1]:.0f}s)", flush=True)
    else:
        _set_state(state)
        for key, lg in groups:
            results[key] = _one_copy(lg)
            print(f"  synthetic {key}: {len(lg)} injections ({results[key][1]:.0f}s)", flush=True)
        _STATE.clear()

    rows = {name: [] for name in dets}
    alert_tot = {name: [0, 0] for name in dets}   # Alerts and detections.
    for key, lg in groups:                         # Sorted order, whatever order the copies finished in.
        for name, (detected, n_alerts, n_true) in results[key][0].items():
            rows[name].append(lg.assign(detected=detected))
            alert_tot[name][0] += n_alerts
            alert_tot[name][1] += n_true
    out = {}
    for name in dets:
        d = pd.concat(rows[name], ignore_index=True)
        n_alerts, n_true = alert_tot[name]
        precision = n_true / n_alerts if n_alerts else np.nan
        by = {}
        for g, sub in d.groupby(group_col, sort=False):
            k, n = int(sub["detected"].sum()), len(sub)
            recall = k / n
            by[str(g)] = {"recall": recall, "detected": k, "n": n, "ci95": H.wilson(k, n),
                          "by_type": {ty: float(s["detected"].mean()) for ty, s in sub.groupby("type")}}
        k, n = int(d["detected"].sum()), len(d)
        recall = k / n
        out[name] = {"by_" + group_col: by, "recall_all": recall, "precision": precision,
                     "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                     "alerts": n_alerts, "true_alerts": n_true}
    return out


# ---------------------------------------------------------------- speed

def timing(raw, feats, tick, det) -> dict:
    span = FEATURE_LOOKBACK + det.history
    ok = np.flatnonzero((feats["split"] == "validation").to_numpy() & feats["score_point"].to_numpy()
                        & (feats["rows_since_restart"].to_numpy() >= WARMUP_ROWS + span))
    pick = np.random.default_rng(0).choice(ok, size=min(TIMING_N, len(ok)), replace=False)
    ms = []
    for i in pick:
        t0 = time.perf_counter()
        det.score_last(compute_features(raw.iloc[i - span:i + 1], tick))
        ms.append(1000 * (time.perf_counter() - t0))
    return {"p50_ms": float(np.percentile(ms, 50)), "p99_ms": float(np.percentile(ms, 99)), "n": len(ms),
            "method": f"compute_features on the last {span + 1} raw rows + score the newest row"}


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--symbol", default="BTC")
    parser.add_argument("--detectors", nargs="+", default=list(BASELINES), choices=sorted(DETECTORS))
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--final", action="store_true", help="required for --split test")
    parser.add_argument("--factors", action="store_true", help="also evaluate the strength sweep (validation only)")
    parser.add_argument("--no-synthetic", action="store_true")
    parser.add_argument("--no-timing", action="store_true")
    parser.add_argument("--workers", type=int, default=1,
                        help="processes for the synthetic evaluation (same results as 1, faster)")
    parser.add_argument("--tag", help="suffix for the output file name (letters, digits, - and _)")
    args = parser.parse_args()
    if args.tag and not all(c.isalnum() or c in "-_" for c in args.tag):
        raise SystemExit("--tag may only contain letters, digits, - and _")
    if args.split == "test":
        guard_test(args)
    if args.factors and args.split != "validation":
        raise SystemExit("--factors is for validation only (S1 stays defined by the medium strength)")

    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    feats = load(con, args.symbol)
    t = seconds(feats["system_time"])
    split = feats["split"].to_numpy()
    sp = feats["score_point"].to_numpy()
    tick = TICK[args.symbol]

    dets = {name: DETECTORS[name]().fit(feats[(split == "train") & sp]) for name in args.detectors}
    is_val = split == "validation"
    scores = {}
    for name, det in dets.items():                      # Validation comes before test, so scoring starts there.
        t0 = time.perf_counter()
        scores[name] = score_from(det, feats, int(np.argmax(is_val)))
        print(f"  scored {name} ({time.perf_counter() - t0:.0f}s)", flush=True)

    # The thresholds are set on uninjected validation data at 10 alerts per day, then frozen.
    target = H.budget(int(is_val.sum()))
    thresholds = {name: H.fit_threshold(s, is_val & sp, t, target) for name, s in scores.items()}

    eval_mask = split == args.split
    periods = {"all": np.ones(len(feats), dtype=bool)}
    if args.split == "test":
        periods["excl_18_april"] = (feats["system_time"].dt.tz_convert("UTC").dt.strftime("%Y-%m-%d")
                                    != CRASH_DAY).to_numpy()
    markers = H.artefact_markers(feats)
    days = eval_mask.sum() / 86_400

    report = {"symbol": args.symbol, "split": args.split, "created": datetime.now(timezone.utc).isoformat(),
              "budget": {"alerts_per_day": H.ALERTS_PER_DAY, "refractory_s": H.REFRACTORY_S,
                         "validation_target_alerts": target},
              "detectors": {}}
    hours = {}
    for name, s in scores.items():
        alerts = H.alert_rows(s, eval_mask & sp, t, thresholds[name])
        nat, hours[name] = natural(feats, t, eval_mask, alerts, periods)
        report["detectors"][name] = {
            "threshold": thresholds[name], "alerts": len(alerts), "alerts_per_day": len(alerts) / days,
            "natural": nat,
            "f3_artefacts": H.artefact_check(markers, alerts, eval_mask & sp & np.isfinite(s)),
        }

    # Paired lift differences against every baseline, using the same resampled hours.
    for name in scores:
        diffs = {}
        for base in BASELINES:
            if base == name or base not in scores:
                continue
            diffs[base] = {}
            for p in periods:
                d = H.lift_samples(hours[name][p]) - H.lift_samples(hours[base][p])   # Paired, as the hours match.
                point = (report["detectors"][name]["natural"][p]["lift"]["point"]
                         - report["detectors"][base]["natural"][p]["lift"]["point"])
                diffs[base][p] = H.summarise(point, d)
        report["detectors"][name]["lift_minus_baseline"] = diffs

    if not (args.no_synthetic and args.no_timing):
        lob_view(con)
        raw = load_raw(con, args.symbol)
        assert (raw["src_row"].to_numpy() == feats["src_row"].to_numpy()).all()
    runs = [] if args.no_synthetic else [("synthetic", "injections", "strength")]
    if args.factors and not args.no_synthetic:
        runs.append(("synthetic_factors", "injections_factors", "factor"))   # Validation only, as checked above.
    for key, file, group in runs:
        log = con.execute(f"SELECT * FROM '{(LABELS / f'{args.symbol}_{file}.parquet').as_posix()}'").df()
        print(f"{key} on {args.split}:")
        res = synthetic(raw, feats, t, eval_mask, tick, dets, thresholds, scores, log[log["split"] == args.split], group,
                        workers=args.workers)
        for name in dets:
            report["detectors"][name][key] = res[name]
    if not args.no_timing:
        for name, det in dets.items():
            report["detectors"][name]["speed"] = timing(raw, feats, tick, det)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{args.symbol}_{args.split}{'_' + args.tag if args.tag else ''}.json"
    path.write_text(json.dumps(report, indent=1, default=float))
    print_summary(report, periods)
    print(f"[done] {path.relative_to(ROOT)}")


def print_summary(report: dict, periods: dict) -> None:
    print(f"\n{report['symbol']} {report['split']}: budget {H.ALERTS_PER_DAY}/day on validation "
          f"({report['budget']['validation_target_alerts']} alerts), {H.REFRACTORY_S} s refractory")
    for name, r in report["detectors"].items():
        print(f"\n== {name}: {r['alerts']} alerts ({r['alerts_per_day']:.1f}/day), threshold {r['threshold']:.4g}")
        for p in periods:
            L, lt = r["natural"][p]["lift"], r["natural"][p]["lead_time"]
            print(f"  [{p}] lift {L['point']:.2f} [{L['ci95'][0]:.2f}, {L['ci95'][1]:.2f}]  "
                  f"({L['alerts_followed_by_burst']}/{L['alerts_labelled']} alerts; base {100 * L['base_rate']:.2f}%)"
                  f"  onsets with an alert <=60 s before: {100 * lt['share_within_60s']:.1f}% of {lt['onsets']}")
            for base, d in r["lift_minus_baseline"].items():
                print(f"      minus {base:<10} {d[p]['point']:+.2f} [{d[p]['ci95'][0]:+.2f}, {d[p]['ci95'][1]:+.2f}]")
        dr = r["natural"]["direction"]["imbalance_l0_sign"]
        print(f"  direction (imbalance sign): {dr['at_alerts']['hit_rate']:.2f} at alerts (n={dr['at_alerts']['n']}) "
              f"vs {dr['all_moments']['hit_rate']:.2f} overall")
        flags = [k for k, v in r["f3_artefacts"].items() if v["flag"]]
        print(f"  F3 artefact flags: {', '.join(flags) or 'none'}  "
              + "  ".join(f"{k} x{v['enrichment']:.1f}" for k, v in r["f3_artefacts"].items()))
        if "synthetic" in r:
            sy = r["synthetic"]
            print("  synthetic recall: " + "  ".join(f"{s} {sy['by_strength'][s]['recall']:.2f}"
                                                     for s in STRENGTHS if s in sy["by_strength"])
                  + f"  | precision {sy['precision']:.2f}  F1 {sy['f1']:.2f}")
            med = sy["by_strength"].get("medium", {}).get("by_type", {})
            print("    medium by type: " + "  ".join(f"{ty} {med.get(ty, np.nan):.2f}" for ty in TYPES))
        if "synthetic_factors" in r:
            print("  sweep recall: " + "  ".join(f"{f} {v['recall']:.2f}"
                                                 for f, v in r["synthetic_factors"]["by_factor"].items()))
        if "speed" in r:
            print(f"  speed: p50 {r['speed']['p50_ms']:.1f} ms, p99 {r['speed']['p99_ms']:.1f} ms")


if __name__ == "__main__":
    main()
