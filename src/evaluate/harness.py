"""Fixed evaluation code: every detector is judged by these functions (docs/DESIGN.md).

Decisions taken here (user, 2026-11-26; see NOTES.md Step 16):
  * Alerts: an alert fires at the first second whose score reaches the
    threshold; no new alert may fire for the next REFRACTORY_S seconds (= the
    30 s horizon), so each alert's (t, t+30] window is its own event and the
    10-per-day budget means 10 separate events.
  * Budget: ALERTS_PER_DAY x (rows in the split / 86,400), threshold set on the
    uninjected validation split, then frozen for test and for injected data.
  * Lift: P(burst in (t, t+30] | alert at t) / P(burst | any score point), in
    the same period, over seconds with a valid 30 s label. 95% interval from a
    block bootstrap over 1-hour blocks (whole clock hours are resampled).
  * Lead time: for each burst onset, the most recent alert at most
    MAX_LEAD_S seconds before it (or at the same second).
  * Direction (exploratory): alerts carry no direction of their own. The
    question is whether simple direction rules work better at alert moments
    than at all moments.
  * Synthetic detection: an alert in the injection window or the 10 s after it.
"""

import numpy as np
import pandas as pd
from scipy import stats

REFRACTORY_S = 30
ALERTS_PER_DAY = 10
MAX_LEAD_S = 300
DETECT_AFTER_S = 10
N_BOOT = 2000
SECS_PER_4H = 14_400
F3_NEAR_4H_S = 120          # "within 2 minutes of a 4-hour mark"
F3_AFTER_WARMUP_ROWS = 60   # "end of a warm-up": the first 60 rows after it


# ---------------------------------------------------------------- alerts and the budget

def alert_rows(score: np.ndarray, valid: np.ndarray, t: np.ndarray, threshold: float,
               refractory: float = REFRACTORY_S) -> np.ndarray:
    """Row positions of alerts: score >= threshold at a valid row, then a refractory period."""
    cand = np.flatnonzero(valid & (score >= threshold))   # NaN scores compare False
    keep, last = [], -np.inf
    for i in cand:
        if t[i] - last >= refractory:
            keep.append(i)
            last = t[i]
    return np.asarray(keep, dtype=np.int64)


def budget(n_rows: int, per_day: float = ALERTS_PER_DAY) -> int:
    """Alert count allowed for a split of n_rows one-second rows."""
    return int(round(per_day * n_rows / 86_400))


def fit_threshold(score: np.ndarray, valid: np.ndarray, t: np.ndarray, target: int,
                  refractory: float = REFRACTORY_S) -> float:
    """Threshold whose alert count is closest to `target` (ties: fewer alerts).

    Binary search for the highest threshold giving at least `target` alerts. The
    count after the refractory rule is non-increasing in the threshold (up to
    rare exceptions), so the search is over the sorted valid scores. When many
    rows share the score at that point (e.g. a binary feature), the count can
    jump far past the target, so the next distinct score above is also tried.
    """
    s = np.sort(score[valid & np.isfinite(score)])[::-1]
    if len(s) == 0 or target <= 0:
        raise ValueError("nothing to set a threshold on")
    lo, hi = 0, len(s) - 1          # find the smallest k with n_alerts(s[k]) >= target
    while lo < hi:
        mid = (lo + hi) // 2
        if len(alert_rows(score, valid, t, s[mid], refractory)) >= target:
            hi = mid
        else:
            lo = mid + 1
    at = s[lo]
    above = s[s > at]
    if len(above) == 0:
        return float(at)
    higher = above.min()
    n_at = len(alert_rows(score, valid, t, at, refractory))
    n_higher = len(alert_rows(score, valid, t, higher, refractory))
    return float(higher if target - n_higher <= n_at - target else at)


# ---------------------------------------------------------------- natural events: lift

def hour_table(t: np.ndarray, labelled: np.ndarray, burst: np.ndarray, alert: np.ndarray) -> pd.DataFrame:
    """Per clock hour: alerts and bursts among labelled score points (the bootstrap's blocks).

    t        seconds since the epoch (UTC)
    labelled score point with a valid 30 s label, inside the evaluated period
    burst    y_burst_30
    alert    boolean, True at alert rows
    """
    a = alert & labelled
    df = pd.DataFrame({"hour": (t // 3600).astype(np.int64), "n": labelled, "b": burst & labelled,
                       "a": a, "ab": a & burst})
    return df.groupby("hour")[["n", "b", "a", "ab"]].sum()


def lift_from_sums(n, b, a, ab):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (ab / a) / (b / n)


def boot_index(n_blocks: int, n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    """Resampled block indices, shape (n_boot, n_blocks). Share them across detectors
    so differences between detectors are paired."""
    return np.random.default_rng(seed).integers(0, n_blocks, size=(n_boot, n_blocks))


def lift_samples(hours: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
    h = hours.to_numpy(dtype=float)[idx]          # (n_boot, n_blocks, 4)
    n, b, a, ab = np.moveaxis(h.sum(axis=1), 1, 0)
    return lift_from_sums(n, b, a, ab)


def summarise(point: float, samples: np.ndarray) -> dict:
    ok = np.isfinite(samples)
    lo, hi = np.percentile(samples[ok], [2.5, 97.5]) if ok.any() else (np.nan, np.nan)
    return {"point": float(point), "ci95": [float(lo), float(hi)], "undefined_share": float(1 - ok.mean())}


def lift(hours: pd.DataFrame, idx: np.ndarray) -> dict:
    n, b, a, ab = hours.sum().to_numpy(dtype=float)
    out = summarise(lift_from_sums(n, b, a, ab), lift_samples(hours, idx))
    out.update({"alerts_labelled": int(a), "alerts_followed_by_burst": int(ab),
                "precision": float(ab / a) if a else np.nan, "base_rate": float(b / n)})
    return out


# ---------------------------------------------------------------- natural events: lead time

def lead_times(alert_t: np.ndarray, onset_t: np.ndarray, max_lead: float = MAX_LEAD_S) -> np.ndarray:
    """Per onset: seconds since the most recent alert at or before it; NaN if none within max_lead."""
    alert_t = np.sort(alert_t)
    j = np.searchsorted(alert_t, onset_t, side="right") - 1
    lead = np.full(len(onset_t), np.nan)
    has = j >= 0
    lead[has] = onset_t[has] - alert_t[j[has]]
    lead[lead > max_lead] = np.nan
    return lead


def lead_summary(lead: np.ndarray) -> dict:
    paired = lead[np.isfinite(lead)]
    return {"onsets": int(len(lead)),
            **{f"share_within_{s}s": float((paired <= s).sum() / len(lead)) if len(lead) else np.nan
               for s in (30, 60, MAX_LEAD_S)},
            "median_lead_s": float(np.median(paired)) if len(paired) else np.nan,
            "leads_s": paired.tolist()}


# ---------------------------------------------------------------- direction (exploratory)

def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [np.nan, np.nan]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(centre - half), float(centre + half)]


def direction_hits(signal: np.ndarray, fwd_ret: np.ndarray, rows: np.ndarray) -> dict:
    """Hit rate of sign(signal) for sign(forward return) at `rows`; ties of either excluded."""
    s, r = np.sign(signal[rows]), np.sign(fwd_ret[rows])
    use = (s != 0) & (r != 0) & np.isfinite(s) & np.isfinite(r)
    k, n = int((s[use] == r[use]).sum()), int(use.sum())
    return {"hit_rate": k / n if n else np.nan, "n": n, "ci95": wilson(k, n)}


# ---------------------------------------------------------------- F3: artefact markers

def artefact_markers(feats: pd.DataFrame) -> dict[str, np.ndarray]:
    s4 = feats["secs_since_4h"].to_numpy()
    rsr = feats["rows_since_restart"].to_numpy()
    rep = feats["repeated"].to_numpy()
    prev_rep = np.concatenate([[False], rep[:-1]]) & (rsr > 0)
    return {
        "near_4h_mark": (s4 < F3_NEAR_4H_S) | (s4 >= SECS_PER_4H - F3_NEAR_4H_S),
        "row_after_stall": prev_rep & ~rep,
        "end_of_warmup": (rsr >= 60) & (rsr < 60 + F3_AFTER_WARMUP_ROWS),
    }


def artefact_check(markers: dict[str, np.ndarray], alerts: np.ndarray, base: np.ndarray) -> dict:
    """Share of alerts on each marker vs its share among all scorable rows.

    `flag` = enriched at least 2x AND one-sided binomial p < 0.05. A flag means
    "investigate before concluding" (F3), not an automatic failure.
    """
    out = {}
    for name, m in markers.items():
        p0 = float(m[base].mean())
        k, n = int(m[alerts].sum()), len(alerts)
        p = stats.binomtest(k, n, p0, alternative="greater").pvalue if n and 0 < p0 < 1 else np.nan
        enrich = (k / n) / p0 if n and p0 else np.nan
        out[name] = {"alerts_on_marker": k, "alerts": n, "alert_share": k / n if n else np.nan,
                     "base_share": p0, "enrichment": enrich, "p_value": float(p),
                     "flag": bool(n and enrich >= 2 and p < 0.05)}
    return out


# ---------------------------------------------------------------- synthetic injections

def match_injections(alert_src_rows: np.ndarray, log: pd.DataFrame,
                     after: int = DETECT_AFTER_S) -> tuple[np.ndarray, np.ndarray]:
    """Which injections were detected, and which alerts were detections.

    Detection window of an injection: rows [start, start + n_rows - 1 + after]
    (sites sit in gap-free stretches, so rows are seconds there).
    Returns (detected per injection row of `log`, true_alert per alert).
    """
    start = log["start_src_row"].to_numpy()
    end = start + log["n_rows"].to_numpy() - 1 + after
    a = np.sort(alert_src_rows)
    first = np.searchsorted(a, start, side="left")
    last = np.searchsorted(a, end, side="right")
    detected = last > first
    true_alert = np.zeros(len(a), dtype=bool)
    for f, l in zip(first, last):
        true_alert[f:l] = True
    return detected, true_alert
