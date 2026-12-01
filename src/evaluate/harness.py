"""The fixed evaluation code. Every detector, including the baselines, is judged
by these functions. The rules they implement are pre-registered in
docs/DESIGN.md ("Evaluation rules"), which is why they are module constants
rather than parameters.
"""

import numpy as np
import pandas as pd
from scipy import stats

from src.ingest.load import SECS_PER_4H, WARMUP_ROWS

REFRACTORY_S = 30
ALERTS_PER_DAY = 10
MAX_LEAD_S = 300
DETECT_AFTER_S = 10
N_BOOT = 2000
BOOT_SEED = 0
F3_NEAR_4H_S = 120          # "Within 2 minutes of a 4-hour mark".
F3_AFTER_WARMUP_ROWS = 60   # "The end of a warm-up", taken as the first 60 rows after it ends.


# ---------------------------------------------------------------- alerts and the budget

def alert_rows(score: np.ndarray, valid: np.ndarray, t: np.ndarray, threshold: float) -> np.ndarray:
    """Return the row positions of alerts, where an alert fires when the score
    reaches the threshold at a valid row and is followed by a refractory period."""
    cand = np.flatnonzero(valid & (score >= threshold))   # NaN scores compare as False, so never alert.
    keep, last = [], -np.inf
    for i in cand:
        if t[i] - last >= REFRACTORY_S:
            keep.append(i)
            last = t[i]
    return np.asarray(keep, dtype=np.int64)


def budget(n_rows: int) -> int:
    """Return the number of alerts allowed for a split of n_rows one-second rows."""
    return int(round(ALERTS_PER_DAY * n_rows / 86_400))


def fit_threshold(score: np.ndarray, valid: np.ndarray, t: np.ndarray, target: int) -> float:
    """Return the threshold whose alert count is closest to `target`, choosing
    fewer alerts in a tie.

    A binary search finds the highest threshold giving at least `target` alerts.
    The count after the refractory rule does not increase with the threshold
    (apart from rare exceptions), so the search runs over the sorted valid
    scores. When many rows share the score at that point (for example with a
    binary feature), the count can jump well past the target, so the next
    distinct score above it is also tried.
    """
    s = np.sort(score[valid & np.isfinite(score)])[::-1]
    if len(s) == 0 or target <= 0:
        raise ValueError("nothing to set a threshold on")
    lo, hi = 0, len(s) - 1          # Find the smallest k with n_alerts(s[k]) >= target.
    while lo < hi:
        mid = (lo + hi) // 2
        if len(alert_rows(score, valid, t, s[mid])) >= target:
            hi = mid
        else:
            lo = mid + 1
    at = s[lo]
    above = s[s > at]
    if len(above) == 0:
        return float(at)
    higher = above.min()
    n_at = len(alert_rows(score, valid, t, at))
    n_higher = len(alert_rows(score, valid, t, higher))
    return float(higher if target - n_higher <= n_at - target else at)


def wilson(k: int, n: int) -> list[float]:
    """Return the 95% Wilson interval for a proportion k/n, such as a hit rate or recall."""
    if n == 0:
        return [np.nan, np.nan]
    z, p = 1.96, k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(centre - half), float(centre + half)]


# ---------------------------------------------------------------- natural events: lift

def hour_table(t: np.ndarray, labelled: np.ndarray, burst: np.ndarray, alert: np.ndarray) -> pd.DataFrame:
    """Count the alerts and bursts among labelled score points in each clock
    hour, which are the blocks used by the bootstrap.

    t        seconds since the epoch (UTC).
    labelled True for score points with a valid 30 s label inside the evaluated period.
    burst    y_burst_30.
    alert    True at alert rows.
    """
    a = alert & labelled
    df = pd.DataFrame({"hour": (t // 3600).astype(np.int64), "n": labelled, "b": burst & labelled,
                       "a": a, "ab": a & burst})
    return df.groupby("hour")[["n", "b", "a", "ab"]].sum()


def lift_from_sums(n, b, a, ab):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (ab / a) / (b / n)


def boot_index(n_blocks: int) -> np.ndarray:
    """Return resampled block indices with shape (n_boot, n_blocks). The seed is
    fixed, so detectors evaluated on the same hours get the same resamples and
    their differences are paired."""
    return np.random.default_rng(BOOT_SEED).integers(0, n_blocks, size=(N_BOOT, n_blocks))


def lift_samples(hours: pd.DataFrame) -> np.ndarray:
    h = hours.to_numpy(dtype=float)[boot_index(len(hours))]   # Shape (n_boot, n_blocks, 4).
    n, b, a, ab = np.moveaxis(h.sum(axis=1), 1, 0)
    return lift_from_sums(n, b, a, ab)


def summarise(point: float, samples: np.ndarray) -> dict:
    ok = np.isfinite(samples)
    lo, hi = np.percentile(samples[ok], [2.5, 97.5]) if ok.any() else (np.nan, np.nan)
    return {"point": float(point), "ci95": [float(lo), float(hi)], "undefined_share": float(1 - ok.mean())}


def lift(hours: pd.DataFrame) -> dict:
    n, b, a, ab = hours.sum().to_numpy(dtype=float)
    out = summarise(lift_from_sums(n, b, a, ab), lift_samples(hours))
    out.update({"alerts_labelled": int(a), "alerts_followed_by_burst": int(ab),
                "precision": float(ab / a) if a else np.nan, "base_rate": float(b / n)})
    return out


# ---------------------------------------------------------------- natural events: lead time

def lead_times(alert_t: np.ndarray, onset_t: np.ndarray) -> np.ndarray:
    """Return, for each onset, the seconds since the most recent alert at or
    before it, or NaN if there was none within MAX_LEAD_S."""
    alert_t = np.sort(alert_t)
    j = np.searchsorted(alert_t, onset_t, side="right") - 1
    lead = np.full(len(onset_t), np.nan)
    has = j >= 0
    lead[has] = onset_t[has] - alert_t[j[has]]
    lead[lead > MAX_LEAD_S] = np.nan
    return lead


def lead_summary(lead: np.ndarray) -> dict:
    paired = lead[np.isfinite(lead)]
    return {"onsets": int(len(lead)),
            **{f"share_within_{s}s": float((paired <= s).sum() / len(lead)) if len(lead) else np.nan
               for s in (30, 60, MAX_LEAD_S)},
            "median_lead_s": float(np.median(paired)) if len(paired) else np.nan,
            "leads_s": paired.tolist()}


# ---------------------------------------------------------------- direction (exploratory)

def direction_hits(signal: np.ndarray, fwd_ret: np.ndarray, rows: np.ndarray) -> dict:
    """Return the hit rate of sign(signal) as a prediction of sign(forward return)
    at `rows`. Rows where either sign is zero are excluded."""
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
        "end_of_warmup": (rsr >= WARMUP_ROWS) & (rsr < WARMUP_ROWS + F3_AFTER_WARMUP_ROWS),
    }


def artefact_check(markers: dict[str, np.ndarray], alerts: np.ndarray, base: np.ndarray) -> dict:
    """Compare the share of alerts on each marker with the marker's share among
    all scorable rows.

    `flag` is set when alerts are enriched at least 2x and a one-sided binomial
    test gives p < 0.05. A flag means the result should be investigated before
    anything is concluded (F3); it is not an automatic failure.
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

def match_injections(alert_src_rows: np.ndarray, log: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Work out which injections were detected, and which alerts were detections.

    An injection's detection window is rows [start, start + n_rows - 1 +
    DETECT_AFTER_S]. Sites sit in gap-free stretches, so rows are seconds there.
    `alert_src_rows` must be in ascending order, as alert_rows returns them.
    Returns (detected per injection row of `log`, true_alert per alert).
    """
    a = np.asarray(alert_src_rows)
    assert (np.diff(a) > 0).all(), "alerts must be in ascending order"
    start = log["start_src_row"].to_numpy()
    end = start + log["n_rows"].to_numpy() - 1 + DETECT_AFTER_S
    first = np.searchsorted(a, start, side="left")
    last = np.searchsorted(a, end, side="right")
    detected = last > first
    true_alert = np.zeros(len(a), dtype=bool)
    for f, l in zip(first, last):
        true_alert[f:l] = True
    return detected, true_alert
