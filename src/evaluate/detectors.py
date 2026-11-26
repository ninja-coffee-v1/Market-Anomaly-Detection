"""Detectors: the interface, the pre-registered alert baselines (docs/DESIGN.md)
and the model ladder (rolling z-score/MAD, Isolation Forest).

A detector turns the per-second feature table (src.features.build) into one
anomaly score per row:

    det = SomeDetector().fit(train_feats)   # training score points only
    score = det.score(feats)                # np.ndarray, len(feats)

Contract (checked in tests/test_evaluate.py for every registered detector):
  * higher score = more anomalous; NaN = cannot score this row;
  * causal: score[i] may use only rows 0..i of `feats`, so scoring a truncated
    table gives the same values for the rows it keeps;
  * `history` = how many rows before t the detector needs, beyond what the
    features already contain. The speed test replays this many extra rows.

Alerts, thresholds and the alert budget are NOT the detector's business: the
harness (src.evaluate.harness) sets one threshold per detector on validation,
so every model is compared at the same alert rate.
"""

import warnings
from functools import partial

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


class Detector:
    name = "detector"
    history = 0

    def fit(self, train: pd.DataFrame) -> "Detector":
        return self

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


def feature_columns(feats: pd.DataFrame) -> list[str]:
    return [c for c in feats.columns if c.startswith("f_")]


def max_abs_per_row(z: np.ndarray) -> np.ndarray:
    """Largest |z| in each row, ignoring NaN; NaN where the whole row is NaN."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # "All-NaN slice"
        return np.nanmax(np.abs(z), axis=1)


# ---------------------------------------------------------------- baselines

class RandomScore(Detector):
    """Random alerts at the same rate: a uniform score per row.

    The score is a hash of `src_row`, not a draw from a generator, so a row gets
    the same score whatever slice is scored and whatever is injected around it.
    """
    name = "random"

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        x = feats["src_row"].to_numpy().astype(np.uint64)
        # splitmix64 finaliser: a well-mixed 64-bit hash
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
        return (x >> np.uint64(11)).astype(np.float64) / 2.0**53


class MaxAbsZ(Detector):
    """Naive "largest z-score": max over every f_ feature of |x - mean| / std,
    with mean and std fitted once on the training score points and frozen.

    Deliberately naive (no robust scaling, no rolling window, no feature
    selection), so it stays distinct from ladder step 1 (rolling z-score/MAD).
    """
    name = "max_abs_z"

    def fit(self, train: pd.DataFrame) -> "MaxAbsZ":
        self.cols = feature_columns(train)
        x = train[self.cols]
        self.mean = x.mean().to_numpy()
        std = x.std().to_numpy()
        self.std = np.where(std > 0, std, np.nan)   # a constant feature carries no signal
        return self

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        return max_abs_per_row((feats[self.cols].to_numpy() - self.mean) / self.std)


class RecentVolatility(Detector):
    """Alert on the highest trailing 30 s realised volatility (f_rv_30).

    A detector has to add something beyond "volatility follows volatility".
    """
    name = "recent_vol"

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        return feats["f_rv_30"].to_numpy(dtype=float)


# Features left out of every ladder model (rungs differ in method, not inputs):
#   f_best_level_empty  0/1 flag: MAD is 0, so any 1 is "infinitely" unusual
#   f_trade_usd, f_cancel_usd, f_limit_usd  per-second flows: the catch-up row
#       after a stall carries ~10 s of flow at once (F3 flag on max_abs_z).
#       Their 10 s / 60 s windowed versions stay in.
LADDER_DROP = ("f_best_level_empty", "f_trade_usd", "f_cancel_usd", "f_limit_usd")
MAD_TO_SD = 1.4826       # MAD x this = standard deviation, for normal data
MEANAD_TO_SD = 1.2533    # mean absolute deviation x this = standard deviation


def ladder_features(feats: pd.DataFrame) -> list[str]:
    return [c for c in feature_columns(feats) if c not in LADDER_DROP]


def robust_scale(x: np.ndarray, use_meanad: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-column median and robust scale (NaN ignored).

    Scale = 1.4826 x MAD, or 1.2533 x the mean absolute deviation for the
    columns in `use_meanad`. Without `use_meanad`, mean-AD is used where the MAD
    is 0 (a feature that is usually exactly its median, e.g. the 1 s return or
    a 1-tick spread). Rolling models must fix `use_meanad` per feature on train:
    deciding it per window makes the scale collapse when a window's MAD turns
    "tiny but positive" (NOTES.md Step 17).
    """
    with warnings.catch_warnings():      # all-NaN columns -> NaN, silently
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(x, axis=0)
        dev = np.abs(x - med)
        mad = np.nanmedian(dev, axis=0)
        meanad = np.nanmean(dev, axis=0)
    if use_meanad is None:
        use_meanad = ~(mad > 0)
    return med, np.where(use_meanad, MEANAD_TO_SD * meanad, MAD_TO_SD * mad)


class RollingRobustZ(Detector):
    """Rolling z-score / MAD per feature; score = the largest |z|.

    Every REFRESH rows (one minute), each feature's median and robust scale are
    recomputed from the previous `window` rows, using clean rows only
    (excluded rows are left out), and used for the next minute. That's exact
    MAD, cheap, and what a live system would do. Blocks are aligned on
    src_row, so the score of a row does not depend on where the table starts
    (as long as the table reaches `window` rows before the row's block).

    Whether a feature's scale is MAD- or mean-AD-based is decided once, on
    train (mean-AD where the training MAD is 0), and kept for every window.
    A feature is scored only if at least a quarter of its window is clean.
    The scale is floored at FLOOR x the feature's training scale, so a dead
    quiet hour can't make tiny moves look extreme.
    """
    REFRESH = 60
    FLOOR = 0.1
    MIN_VALID = 0.25

    def __init__(self, window: int):
        self.window = window
        self.history = window + self.REFRESH
        self.name = f"robust_z_{window // 60}m"

    def fit(self, train: pd.DataFrame) -> "RollingRobustZ":
        self.cols = ladder_features(train)
        x = train[self.cols].to_numpy(dtype=float)
        med, scale = robust_scale(x)
        self.use_meanad = ~(np.nanmedian(np.abs(x - med), axis=0) > 0)   # training MAD is 0
        self.floor = self.FLOOR * scale
        return self

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        x = feats[self.cols].to_numpy(dtype=float)
        clean = np.where(feats["score_point"].to_numpy()[:, None], x, np.nan)
        src = feats["src_row"].to_numpy()
        block = src // self.REFRESH
        starts = np.flatnonzero(np.r_[True, block[1:] != block[:-1]])
        ends = np.r_[starts[1:], len(src)]
        out = np.full(len(src), np.nan)
        for s, e in zip(starts, ends):
            b0 = block[s] * self.REFRESH
            if src[0] > b0 - self.window:          # table doesn't reach back a full window
                continue
            h0, h1 = np.searchsorted(src, [b0 - self.window, b0])
            hist = clean[h0:h1]
            med, scale = robust_scale(hist, self.use_meanad)
            enough = (~np.isnan(hist)).sum(axis=0) >= self.MIN_VALID * self.window
            scale = np.where(enough, np.fmax(scale, self.floor), np.nan)
            out[s:e] = max_abs_per_row((x[s:e] - med) / scale)
        return out


# Bounded or already-logged features keep their raw values; every other feature
# gets a signed log so its heavy tail can't take over the forest's splits.
IFOREST_RAW_PREFIXES = ("f_imbalance_", "f_trade_imb_", "f_depth5_")


class IsolationForestDetector(Detector):
    """Isolation Forest on the current second's features (NOTES.md Step 18).

    Inputs: the same features as the rolling z-score. Unbounded features are
    transformed with sign(x) * log1p(|x| / s), s = the feature's robust scale on
    train, because the forest splits uniformly between each feature's min and
    max: without it, the heaviest tail would decide most splits. Fitted once on
    the training score points and frozen. Score = -score_samples (higher = more
    anomalous); a row with any NaN feature is not scored. Contamination is
    irrelevant: the harness sets the threshold from the alert budget.
    """

    def __init__(self, n_estimators: int, max_samples: int, seed: int = 0):
        self.n_estimators, self.max_samples, self.seed = n_estimators, max_samples, seed
        self.name = f"iforest_t{n_estimators}_s{max_samples}" + (f"_seed{seed}" if seed else "")

    def transform(self, feats: pd.DataFrame) -> np.ndarray:
        x = feats[self.cols].to_numpy(dtype=float, copy=True)   # never write into the caller's frame
        x[:, self.log] = np.sign(x[:, self.log]) * np.log1p(np.abs(x[:, self.log]) / self.scale)
        return x

    def fit(self, train: pd.DataFrame) -> "IsolationForestDetector":
        self.cols = ladder_features(train)
        self.log = np.array([not c.startswith(IFOREST_RAW_PREFIXES) for c in self.cols])
        _, scale = robust_scale(train[self.cols].to_numpy(dtype=float))
        self.scale = np.where(scale[self.log] > 0, scale[self.log], 1.0)   # constant on train: plain log1p
        x = self.transform(train)
        x = x[np.isfinite(x).all(axis=1)]
        self.forest = IsolationForest(n_estimators=self.n_estimators, max_samples=min(self.max_samples, len(x)),
                                      random_state=self.seed).fit(x)
        return self

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        x = self.transform(feats)
        ok = np.isfinite(x).all(axis=1)
        out = np.full(len(x), np.nan)
        if ok.any():
            out[ok] = -self.forest.score_samples(x[ok])
        return out


BASELINES = {d.name: d for d in (RandomScore, MaxAbsZ, RecentVolatility)}
# Ladder models, as zero-argument factories. Step 1: three windows; step 2: the
# tuning grid. Each step's variant is chosen on validation lift (NOTES.md).
LADDER = {
    **{RollingRobustZ(w).name: partial(RollingRobustZ, w) for w in (600, 3600, 14_400)},
    **{IsolationForestDetector(t, m).name: partial(IsolationForestDetector, t, m)
       for t in (100, 300) for m in (256, 1024, 4096)},
    # step 2 winner (validation lift), re-fitted with other seeds to check stability
    **{IsolationForestDetector(300, 256, seed).name: partial(IsolationForestDetector, 300, 256, seed)
       for seed in (1, 2)},
}
DETECTORS = {**BASELINES, **LADDER}
