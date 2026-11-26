"""Detector interface and the pre-registered alert baselines (docs/DESIGN.md).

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

import numpy as np
import pandas as pd


class Detector:
    name = "detector"
    history = 0

    def fit(self, train: pd.DataFrame) -> "Detector":
        return self

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


def feature_columns(feats: pd.DataFrame) -> list[str]:
    return [c for c in feats.columns if c.startswith("f_")]


# ---------------------------------------------------------------- baselines

class RandomScore(Detector):
    """Random alerts at the same rate: a uniform score per row.

    The score is a hash of `src_row`, not a draw from a generator, so a row gets
    the same score whatever slice is scored and whatever is injected around it.
    """
    name = "random"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        x = feats["src_row"].to_numpy().astype(np.uint64) + np.uint64(self.seed) * np.uint64(0x9E3779B97F4A7C15)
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
        z = np.abs((feats[self.cols].to_numpy() - self.mean) / self.std)
        out = np.full(len(z), np.nan)
        has = ~np.isnan(z).all(axis=1)
        out[has] = np.nanmax(z[has], axis=1)
        return out


class RecentVolatility(Detector):
    """Alert on the highest trailing 30 s realised volatility (f_rv_30).

    A detector has to add something beyond "volatility follows volatility".
    """
    name = "recent_vol"

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        return feats["f_rv_30"].to_numpy(dtype=float)


BASELINES = {d.name: d for d in (RandomScore, MaxAbsZ, RecentVolatility)}
DETECTORS = dict(BASELINES)   # models from the ladder are registered here as they are built
