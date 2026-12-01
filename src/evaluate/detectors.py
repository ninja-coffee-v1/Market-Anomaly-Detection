"""Detectors: the shared interface, the pre-registered alert baselines
(docs/DESIGN.md) and the model ladder (rolling z-score/MAD, Isolation Forest,
BOCPD and the autoencoder).

A detector turns the per-second feature table (src.features.build) into one
anomaly score per row:

    det = SomeDetector().fit(train_feats)   # training score points only
    score = det.score(feats)                # np.ndarray, len(feats)

Every registered detector must meet the following contract, which is checked
in tests/test_evaluate.py:
  * a higher score means more anomalous, and NaN means the row cannot be scored;
  * scoring is causal, so score[i] may only use rows 0..i of `feats`, and
    scoring a truncated table gives the same values for the rows it keeps;
  * `history` is the number of rows before t that the detector needs, beyond
    what the features already contain. The speed test replays this many extra
    rows.

Alerts, thresholds and the alert budget are left to the harness
(src.evaluate.harness), which sets one threshold per detector on validation so
that every model is compared at the same alert rate.
"""

import warnings
from functools import partial

import numpy as np
import pandas as pd
from scipy.special import gammaln
from sklearn.ensemble import IsolationForest


class Detector:
    name = "detector"
    history = 0

    def fit(self, train: pd.DataFrame) -> "Detector":
        return self

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def score_last(self, feats: pd.DataFrame) -> float:
        """Score only the newest row, which is what the speed test times. This
        must equal score(feats)[-1]."""
        return float(self.score(feats)[-1])


def feature_columns(feats: pd.DataFrame) -> list[str]:
    return [c for c in feats.columns if c.startswith("f_")]


def max_abs_per_row(z: np.ndarray) -> np.ndarray:
    """Return the largest |z| in each row, ignoring NaN, or NaN where the whole
    row is NaN."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # Silences "All-NaN slice", which is expected here.
        return np.nanmax(np.abs(z), axis=1)


# ---------------------------------------------------------------- baselines

class RandomScore(Detector):
    """Random alerts at the same rate, from a uniform score per row.

    The score is a hash of `src_row` rather than a draw from a generator, so a
    row gets the same score whichever slice is scored and whatever is injected
    around it.
    """
    name = "random"

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        x = feats["src_row"].to_numpy().astype(np.uint64)
        # The splitmix64 finaliser, which gives a well-mixed 64-bit hash.
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
        return (x >> np.uint64(11)).astype(np.float64) / 2.0**53


class MaxAbsZ(Detector):
    """The naive "largest z-score" baseline: the maximum over every f_ feature
    of |x - mean| / std, with the mean and standard deviation fitted once on the
    training score points and then frozen.

    It is deliberately naive (no robust scaling, no rolling window and no
    feature selection), so that it stays distinct from ladder step 1, the
    rolling z-score/MAD.
    """
    name = "max_abs_z"

    def fit(self, train: pd.DataFrame) -> "MaxAbsZ":
        self.cols = feature_columns(train)
        x = train[self.cols]
        self.mean = x.mean().to_numpy()
        std = x.std().to_numpy()
        self.std = np.where(std > 0, std, np.nan)   # A constant feature carries no signal, so it is ignored.
        return self

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        return max_abs_per_row((feats[self.cols].to_numpy() - self.mean) / self.std)


class RecentVolatility(Detector):
    """Alerts on the highest trailing 30 s realised volatility (f_rv_30).

    This baseline exists because a detector has to add something beyond
    "volatility follows volatility".
    """
    name = "recent_vol"

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        return feats["f_rv_30"].to_numpy(dtype=float)


# These features are left out of every ladder model, so that the rungs differ
# in method rather than in inputs:
#   f_best_level_empty  is a 0/1 flag whose MAD is 0, so any 1 would look
#       "infinitely" unusual.
#   f_trade_usd, f_cancel_usd, f_limit_usd  are per-second flows. The catch-up
#       row after a stall carries about 10 s of flow at once (the F3 flag on
#       max_abs_z). Their 10 s and 60 s windowed versions are kept.
LADDER_DROP = ("f_best_level_empty", "f_trade_usd", "f_cancel_usd", "f_limit_usd")
MAD_TO_SD = 1.4826       # The MAD times this gives the standard deviation for normal data.
MEANAD_TO_SD = 1.2533    # The mean absolute deviation times this gives the standard deviation.


def ladder_features(feats: pd.DataFrame) -> list[str]:
    return [c for c in feature_columns(feats) if c not in LADDER_DROP]


def robust_scale(x: np.ndarray, use_meanad: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return the median and robust scale of each column, ignoring NaN.

    The scale is 1.4826 x the MAD, or 1.2533 x the mean absolute deviation for
    the columns in `use_meanad`. Without `use_meanad`, the mean absolute
    deviation is used wherever the MAD is 0, which happens for features that
    usually sit exactly at their median (for example the 1 s return, or a
    1-tick spread). Rolling models must fix `use_meanad` per feature on train,
    because deciding it per window lets the scale collapse whenever a window's
    MAD becomes tiny but positive (NOTES.md Step 17).
    """
    with warnings.catch_warnings():      # All-NaN columns give NaN, which is the intended result.
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(x, axis=0)
        dev = np.abs(x - med)
        mad = np.nanmedian(dev, axis=0)
        meanad = np.nanmean(dev, axis=0)
    if use_meanad is None:
        use_meanad = ~(mad > 0)
    return med, np.where(use_meanad, MEANAD_TO_SD * meanad, MAD_TO_SD * mad)


class MinuteBlockDetector(Detector):
    """A base class for detectors whose statistics restart every minute from a
    fixed lookback.

    Every REFRESH rows (one minute, aligned on src_row), a block's computation
    starts `lookback` rows before the block and runs through it. A row's score
    therefore depends only on the last lookback + REFRESH rows, which makes it
    exactly causal and allows the scored table to start anywhere. Subclasses set
    `lookback` and use blocks() in score().
    """
    REFRESH = 60
    lookback: int

    @property
    def history(self) -> int:
        return self.lookback + self.REFRESH

    def blocks(self, src: np.ndarray):
        """Yield (start, end, lookback_start) row positions for each minute block
        whose full lookback is in the table. Other blocks are skipped, so their
        scores stay NaN."""
        block = src // self.REFRESH
        starts = np.flatnonzero(np.r_[True, block[1:] != block[:-1]])
        ends = np.r_[starts[1:], len(src)]
        for s, e in zip(starts, ends):
            b0 = block[s] * self.REFRESH
            if src[0] > b0 - self.lookback:
                continue
            yield s, e, np.searchsorted(src, b0 - self.lookback)

    def score_last(self, feats: pd.DataFrame) -> float:
        """Score only the newest row's block. The table is started one lookback
        before that block, so earlier blocks lack a full lookback and are
        skipped, which gives the same value much faster."""
        src = feats["src_row"].to_numpy()
        h0 = np.searchsorted(src, src[-1] // self.REFRESH * self.REFRESH - self.lookback)
        return float(self.score(feats.iloc[h0:])[-1])


class RollingRobustZ(MinuteBlockDetector):
    """A rolling z-score/MAD per feature, where the score is the largest |z|.

    Every REFRESH rows (one minute), each feature's median and robust scale are
    recomputed from the previous `window` rows, using clean rows only, and are
    then used for the next minute. This gives an exact MAD cheaply, and is what
    a live system would do. Blocks are aligned on src_row, so a row's score does
    not depend on where the table starts, provided the table reaches `window`
    rows before the row's block.

    Whether a feature's scale is based on the MAD or the mean absolute deviation
    is decided once on train (the mean absolute deviation where the training MAD
    is 0) and kept for every window. A feature is only scored if at least a
    quarter of its window is clean. The scale is floored at FLOOR x the
    feature's training scale, so that a very quiet hour cannot make tiny moves
    look extreme.
    """
    FLOOR = 0.1
    MIN_VALID = 0.25

    def __init__(self, window: int):
        self.window = self.lookback = window
        self.name = f"robust_z_{window // 60}m"

    def fit(self, train: pd.DataFrame) -> "RollingRobustZ":
        self.cols = ladder_features(train)
        x = train[self.cols].to_numpy(dtype=float)
        med, scale = robust_scale(x)
        self.use_meanad = ~(np.nanmedian(np.abs(x - med), axis=0) > 0)   # Where the training MAD is 0.
        self.floor = self.FLOOR * scale
        return self

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        x = feats[self.cols].to_numpy(dtype=float)
        clean = np.where(feats["score_point"].to_numpy()[:, None], x, np.nan)
        out = np.full(len(x), np.nan)
        for s, e, h0 in self.blocks(feats["src_row"].to_numpy()):
            hist = clean[h0:s]                      # The window before the block.
            med, scale = robust_scale(hist, self.use_meanad)
            enough = (~np.isnan(hist)).sum(axis=0) >= self.MIN_VALID * self.window
            scale = np.where(enough, np.fmax(scale, self.floor), np.nan)
            out[s:e] = max_abs_per_row((x[s:e] - med) / scale)
        return out


# Bounded or already-logged features keep their raw values. Every other feature
# gets a signed log, so that its heavy tail cannot dominate (Isolation Forest,
# BOCPD and the autoencoder).
SIGNED_LOG_RAW_PREFIXES = ("f_imbalance_", "f_trade_imb_", "f_depth5_")


class SignedLog:
    """Applies sign(x) * log1p(|x| / s) to the unbounded features, where s is
    the robust scale on train.

    It is fitted once on train and then frozen. A feature that is constant on
    train gets a plain log1p (s = 1).
    """

    def __init__(self, train: pd.DataFrame, cols: list[str]):
        self.cols = cols
        self.log = np.array([not c.startswith(SIGNED_LOG_RAW_PREFIXES) for c in cols])
        _, scale = robust_scale(train[cols].to_numpy(dtype=float))
        self.scale = np.where(scale[self.log] > 0, scale[self.log], 1.0)

    def __call__(self, feats: pd.DataFrame) -> np.ndarray:
        x = feats[self.cols].to_numpy(dtype=float, copy=True)   # A copy, so the caller's frame is never written to.
        x[:, self.log] = np.sign(x[:, self.log]) * np.log1p(np.abs(x[:, self.log]) / self.scale)
        return x


class IsolationForestDetector(Detector):
    """An Isolation Forest on the current second's features (NOTES.md Step 18).

    The inputs are the ladder features passed through SignedLog. This is needed
    because the forest splits uniformly between each feature's minimum and
    maximum, so without it the heaviest tail would decide most of the splits.
    The forest is fitted once on the training score points and then frozen. The
    score is -score_samples, so a higher score is more anomalous, and a row with
    any NaN feature is not scored. The contamination setting is irrelevant here,
    as the harness sets the threshold from the alert budget.
    """

    def __init__(self, n_estimators: int, max_samples: int, seed: int = 0):
        self.n_estimators, self.max_samples, self.seed = n_estimators, max_samples, seed
        self.name = f"iforest_t{n_estimators}_s{max_samples}" + (f"_seed{seed}" if seed else "")

    def fit(self, train: pd.DataFrame) -> "IsolationForestDetector":
        self.cols = ladder_features(train)
        self.transform = SignedLog(train, self.cols)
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


# ---------------------------------------------------------------- ladder step 3

def _logsumexp(a: np.ndarray) -> float:
    m = a.max()
    return m + np.log(np.exp(a - m).sum())


class BOCPD(MinuteBlockDetector):
    """Bayesian online changepoint detection (Adams & MacKay 2007).

    The inputs are the ladder features passed through SignedLog, then
    standardised with the training median and robust scale. Each feature has a
    Normal model with unknown mean and variance (a Normal-Gamma prior, giving a
    Student-t predictive), and the features are combined on the assumption that
    they are independent. The hazard is 1 / the expected gap between
    changepoints, and run lengths are capped at RMAX rows.

    The score is -log P(the last changepoint was more than RECENT rows ago |
    the data so far), which can be read as "the regime has just changed". It
    ranks rows exactly as P(last change <= RECENT rows ago) would, but keeps
    resolution near certainty, where that probability rounds to 1.0 for about 1%
    of seconds and would otherwise cause ties at the alert budget.

    Memory is bounded, so the scores are exactly causal. Every REFRESH rows
    (aligned on src_row, as for the rolling z-score), the recursion restarts
    LOOKBACK rows before the block and runs forward through it, so a row's score
    depends only on the last LOOKBACK + REFRESH rows. Excluded rows and rows
    with a NaN feature are skipped, which means they are neither used for
    updates nor scored.
    """
    LOOKBACK = 600
    RMAX = 600
    RECENT = 10
    PRUNE = 100.0         # Runs below e^-100 x the most likely run are dropped for speed (see _run).
    MU0, KAPPA0, ALPHA0, BETA0 = 0.0, 1.0, 1.0, 1.0   # A weak prior, on the standardised scale.

    def __init__(self, expected_gap: int):
        self.expected_gap = expected_gap
        self.lookback = self.LOOKBACK
        self.name = f"bocpd_h{expected_gap // 60}m"
        r = np.arange(self.RMAX + 1)[:, None]          # A run of length r has seen r observations.
        kappa, alpha = self.KAPPA0 + r, self.ALPHA0 + r / 2
        nu = 2 * alpha
        self.log_c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi)
        self.var_factor = (kappa + 1) / (alpha * kappa)  # The predictive scale squared is beta times this.
        self.inv_nu = 1 / nu
        self.power = alpha + 0.5
        self.shrink = kappa / (kappa + 1)               # The posterior mean is shrink * mu + (1 - shrink) * x.

    def fit(self, train: pd.DataFrame) -> "BOCPD":
        self.cols = ladder_features(train)
        self.transform = SignedLog(train, self.cols)
        self.center, scale = robust_scale(self.transform(train))
        self.spread = np.where(scale > 0, scale, 1.0)
        return self

    def standardise(self, feats: pd.DataFrame) -> np.ndarray:
        return (self.transform(feats) - self.center) / self.spread

    def log_predictive(self, x: np.ndarray, mu: np.ndarray, beta: np.ndarray, age: np.ndarray) -> np.ndarray:
        """Return the Student-t log density of x under each run's posterior, with
        shape (runs, features).

        A run of age r has seen r observations, so its predictive has
        df = 2 alpha_r, loc = mu and scale^2 = beta (kappa_r + 1) / (alpha_r kappa_r).
        """
        var = beta * self.var_factor[age]
        return (self.log_c[age] - 0.5 * np.log(var)
                - self.power[age] * np.log1p((x - mu) ** 2 * self.inv_nu[age] / var))

    def _run(self, z: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """Return the score after each valid row of z (see the class docstring),
        and NaN elsewhere.

        Each run is stored in a slot from when it starts until it ends, so
        nothing has to be shifted at each step. Runs whose log posterior falls
        more than PRUNE below the most likely run are dropped, which is the
        approximation Adams & MacKay suggest. The exception is the most likely
        run older than RECENT, which the score needs. Runs longer than RMAX are
        also dropped.
        """
        log_h = np.log(1 / self.expected_gap)
        log_1mh = np.log1p(-1 / self.expected_gap)
        nf = z.shape[1]
        cap = self.RMAX + 2
        mu, beta = np.empty((cap, nf)), np.empty((cap, nf))
        logw, age = np.empty(cap), np.empty(cap, dtype=np.int64)
        free = list(range(1, cap))
        act = np.array([0])
        mu[0], beta[0], logw[0], age[0] = self.MU0, self.BETA0, 0.0, 0
        out = np.full(len(z), np.nan)
        for i in np.flatnonzero(valid):
            x = z[i]
            g = age[act]
            dev = x - mu[act]
            a = logw[act] + self.log_predictive(x, mu[act], beta[act], g).sum(axis=1)
            cp = _logsumexp(a + log_h)
            logw[act] = a + log_1mh                      # Every existing run grows by one.
            sh = self.shrink[g]
            beta[act] += sh * dev ** 2 / 2
            mu[act] += (1 - sh) * dev
            age[act] = g + 1
            slot = free.pop()                            # The run that starts now.
            mu[slot], beta[slot], logw[slot], age[slot] = self.MU0, self.BETA0, cp, 0
            act = np.append(act, slot)
            too_long = age[act] > self.RMAX              # Dropped before normalising, as in the exact version.
            free.extend(act[too_long].tolist())
            act = act[~too_long]
            logw[act] -= _logsumexp(logw[act])
            old = age[act] > self.RECENT
            out[i] = -_logsumexp(logw[act][old]) if old.any() else np.inf
            weak = logw[act] < logw[act].max() - self.PRUNE
            if old.any():                                # The most likely long run is always kept,
                weak[np.flatnonzero(old)[np.argmax(logw[act][old])]] = False   # so that the score stays finite.
            free.extend(act[weak].tolist())
            act = act[~weak]
        return out

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        z = self.standardise(feats)
        valid = feats["score_point"].to_numpy() & np.isfinite(z).all(axis=1)
        out = np.full(len(z), np.nan)
        for s, e, h0 in self.blocks(feats["src_row"].to_numpy()):
            out[s:e] = self._run(z[h0:e], valid[h0:e])[s - h0:]
        return out


def _autoencoder(window: int, bottleneck: int, seed: int = 0) -> Detector:
    from src.evaluate.autoencoder import ConvAutoencoder   # Imported here so PyTorch is only loaded when needed.
    return ConvAutoencoder(window, bottleneck, seed)


def _autoencoder_name(window: int, bottleneck: int, seed: int = 0) -> str:
    return f"ae_w{window}_b{bottleneck}" + (f"_seed{seed}" if seed else "")


BASELINES = {d.name: d for d in (RandomScore, MaxAbsZ, RecentVolatility)}
# The ladder models, as zero-argument factories. Step 1 has three windows, step 2
# the tuning grid, step 3 three hazards (expected gaps of 5 min, 30 min and 2 h),
# and step 4 window x bottleneck. Each step's variant is chosen on validation
# lift (NOTES.md).
LADDER = {
    **{RollingRobustZ(w).name: partial(RollingRobustZ, w) for w in (600, 3600, 14_400)},
    **{IsolationForestDetector(t, m).name: partial(IsolationForestDetector, t, m)
       for t in (100, 300) for m in (256, 1024, 4096)},
    # The step 2 choice (by validation lift), re-fitted with other seeds to check its stability.
    **{IsolationForestDetector(300, 256, seed).name: partial(IsolationForestDetector, 300, 256, seed)
       for seed in (1, 2)},
    **{BOCPD(g).name: partial(BOCPD, g) for g in (300, 1800, 7200)},
    **{_autoencoder_name(w, b): partial(_autoencoder, w, b) for w in (30, 60, 120) for b in (8, 16)},
    # The step 4 choice (by validation lift), re-fitted with other seeds to check its stability.
    **{_autoencoder_name(30, 16, seed): partial(_autoencoder, 30, 16, seed) for seed in (1, 2)},
}
DETECTORS = {**BASELINES, **LADDER}
