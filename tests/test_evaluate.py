"""Tests for the evaluation harness (src/evaluate/).

Each rule that the harness fixes in advance has a test that a plausible wrong
implementation would fail. These cover the refractory period, the budget, the
edges of the detection window, lead times, the lift arithmetic and detector
causality. The rolling z-score/MAD detector and BOCPD have their own tests on a
longer table, as their windows do not fit in the 400-row synthetic book.
"""

import numpy as np
import pandas as pd
import pytest

from src.evaluate import harness as H
from src.evaluate.detectors import BOCPD, DETECTORS, LADDER_DROP, RollingRobustZ
from src.evaluate.run import changed_rows, rescore_changed
from src.features.build import compute_features
from src.ingest.load import WARMUP_ROWS
from tests.test_features import TICK, synthetic_raw


# ---------------------------------------------------------------- alerts

def test_refractory_suppresses_a_run_but_not_a_later_event():
    t = np.arange(100.0)
    score = np.zeros(100)
    score[10:50] = 1.0          # 40 s above the threshold.
    valid = np.ones(100, dtype=bool)
    assert H.alert_rows(score, valid, t, 1.0).tolist() == [10, 40]   # 40 = 10 + 30, so an alert is allowed again.


def test_alerts_never_on_invalid_rows_or_nan_scores():
    t = np.arange(10.0)
    score = np.array([np.nan, 5, 5, 0, 0, 0, 0, 0, 0, 0])
    valid = np.array([True, False, True] + [True] * 7)
    assert H.alert_rows(score, valid, t, 1.0).tolist() == [2]


def test_refractory_is_in_seconds_not_rows():
    t = np.array([0.0, 1, 2, 100, 101])     # A gap between rows 2 and 3.
    score = np.ones(5)
    assert H.alert_rows(score, np.ones(5, bool), t, 1.0).tolist() == [0, 3]


def test_threshold_hits_the_budget():
    rng = np.random.default_rng(0)
    n = 2 * 86_400
    score, t, valid = rng.random(n), np.arange(n, dtype=float), np.ones(n, dtype=bool)
    target = H.budget(n)
    assert target == 20
    thr = H.fit_threshold(score, valid, t, target)
    assert len(H.alert_rows(score, valid, t, thr)) == target


def test_threshold_steps_over_a_plateau_of_tied_scores():
    n = 2 * 86_400
    t, valid = np.arange(n, dtype=float), np.ones(n, dtype=bool)
    score = np.zeros(n)
    score[np.arange(0, n, 600)] = 5.0      # 288 tied, well-separated events.
    score[np.arange(300, 300 + 18 * 600, 600)] = 6.0 + np.arange(18)   # 18 distinct higher ones.
    thr = H.fit_threshold(score, valid, t, 20)
    assert thr == 6.0 and len(H.alert_rows(score, valid, t, thr)) == 18   # 18 is closer to 20 than 306 is.


# ---------------------------------------------------------------- synthetic matching

def test_detection_window_edges():
    log = pd.DataFrame({"start_src_row": [1000], "n_rows": [5]})   # The window covers rows 1000-1004.
    last_ok = 1004 + H.DETECT_AFTER_S
    for row, hit in ((999, False), (1000, True), (last_ok, True), (last_ok + 1, False)):
        detected, true_alert = H.match_injections(np.array([row]), log)
        assert detected[0] == hit and true_alert[0] == hit, row


def test_one_alert_per_injection_counted_and_extra_alerts_true():
    log = pd.DataFrame({"start_src_row": [100, 5000], "n_rows": [10, 1]})
    detected, true_alert = H.match_injections(np.array([50, 101, 105, 3000]), log)
    assert detected.tolist() == [True, False]
    assert true_alert.tolist() == [False, True, True, False]


# ---------------------------------------------------------------- natural events

def test_lead_time_uses_the_most_recent_alert_within_the_limit():
    alerts = np.array([0.0, 100, 1000])
    onsets = np.array([100, 150, 1000 + H.MAX_LEAD_S + 1, 50])
    lead = H.lead_times(alerts, onsets)
    assert lead[0] == 0 and lead[1] == 50 and np.isnan(lead[2]) and lead[3] == 50


def test_lift_arithmetic_and_bootstrap():
    # 2 hours, with a base rate of 10/200 = 5% and 4 alerts, 2 of them followed by a burst, so 50% and a lift of 10.
    hours = pd.DataFrame({"n": [100, 100], "b": [5, 5], "a": [2, 2], "ab": [1, 1]})
    out = H.lift(hours)
    assert out["point"] == pytest.approx(10.0)
    assert out["ci95"] == pytest.approx([10.0, 10.0])   # The hours are identical, so there is no spread.


def test_hour_table_counts_only_labelled_rows():
    t = np.arange(7200.0)
    labelled = np.ones(7200, bool)
    labelled[:10] = False
    burst = np.zeros(7200, bool)
    burst[:20] = True
    alert = np.zeros(7200, bool)
    alert[[5, 15]] = True
    h = H.hour_table(t, labelled, burst, alert)
    assert h.loc[0].tolist() == [3590, 10, 1, 1]


def test_artefact_check_flags_enriched_marker():
    n = 10_000
    marker = np.zeros(n, bool)
    marker[:100] = True                          # 1% of rows.
    alerts = np.r_[np.arange(10), np.arange(5000, 5010)]   # Half of the alerts are on the marker.
    out = H.artefact_check({"m": marker}, alerts, np.ones(n, bool))["m"]
    assert out["flag"] and out["enrichment"] == pytest.approx(50)
    out = H.artefact_check({"m": marker}, np.arange(5000, 5020), np.ones(n, bool))["m"]
    assert not out["flag"]


# ---------------------------------------------------------------- detectors

def fitted_on_synthetic(name):
    feats = compute_features(synthetic_raw(), TICK)
    det = DETECTORS[name]()
    if det.history > len(feats) // 2:      # Checked before fitting, as there may be nothing to fit on.
        pytest.skip("history longer than the synthetic book: tested on a longer table below")
    return feats, det.fit(feats[feats["score_point"]])


@pytest.mark.parametrize("name", sorted(DETECTORS))
def test_detector_is_causal(name):
    """Scoring a truncated table must not change the scores of the rows it keeps."""
    feats, det = fitted_on_synthetic(name)
    full = det.score(feats)
    assert np.isfinite(full).any()          # An all-NaN detector would otherwise pass trivially.
    for cut in (120, 250, 330):
        np.testing.assert_array_equal(det.score(feats.iloc[:cut]), full[:cut])


@pytest.mark.parametrize("name", sorted(DETECTORS))
def test_detector_scores_every_clean_row(name):
    feats, det = fitted_on_synthetic(name)
    score = det.score(feats)
    assert len(score) == len(feats)
    full = feats["score_point"] & feats.filter(like="f_").notna().all(axis=1)   # Every feature is present.
    # A windowed detector needs `history` rows of the segment before it can score.
    full &= feats["rows_since_restart"] >= WARMUP_ROWS + 60 + det.history
    if full.sum() < 20:
        pytest.skip("too few rows with a full history in the synthetic book: tested on a longer table below")
    assert np.isfinite(score[full.to_numpy()]).all()


# ---------------------------------------------------------------- rolling z-score / MAD

WINDOW = 120   # A short window, so that a small table holds several blocks of history.


def long_feats() -> pd.DataFrame:
    n = 1_000
    rng = np.random.default_rng(1)
    cols = ["f_a", "f_b", "f_ret_1s"] + list(LADDER_DROP)
    df = pd.DataFrame(rng.normal(size=(n, len(cols))), columns=cols)
    df["f_ret_1s"] = np.where(rng.random(n) < 0.8, 0.0, rng.normal(size=n))   # Usually exactly 0, so the MAD is 0.
    df["src_row"] = np.arange(n) + 7          # Blocks are not aligned with the start of the table.
    df["score_point"] = rng.random(n) > 0.1
    return df


def fitted(df):
    return RollingRobustZ(WINDOW).fit(df[df["score_point"]])


def test_robust_z_is_causal_at_any_cut():
    df = long_feats()
    det = fitted(df)
    full = det.score(df)
    for start, stop in ((0, 500), (0, 613), (300, 1000), (377, 801)):
        part = det.score(df.iloc[start:stop])
        kept = np.isfinite(part)
        assert kept.sum() > 0
        np.testing.assert_array_equal(part[kept], full[start:stop][kept])


def test_robust_z_scores_once_history_is_full():
    df = long_feats()
    score = fitted(df).score(df)
    first_full_block = (df["src_row"] // 60 * 60 >= df["src_row"].iloc[0] + WINDOW).to_numpy()
    assert np.isfinite(score[first_full_block]).all()
    assert np.isnan(score[~first_full_block]).all()


def test_robust_z_uses_only_clean_rows_before_its_block():
    df = long_feats()
    det = fitted(df)
    pos = 650
    block = df["src_row"].to_numpy() // 60
    start = int(np.flatnonzero(block == block[pos])[0])      # The first row of pos's block.

    def shifted(rows):
        d = df.copy()
        d.loc[rows, "f_a"] += 100.0           # Shift many rows, which is enough to move a median.
        return det.score(d)[pos]

    hist = np.arange(start - WINDOW, start)
    excluded = ~df["score_point"].to_numpy()
    base = det.score(df)[pos]
    assert shifted(hist[~excluded[hist]][-30:]) != base     # Clean history rows are used.
    assert shifted(hist[excluded[hist]]) == base            # Excluded history rows are ignored.
    assert shifted(range(start, pos)) == base               # Within the same block, the statistics are frozen for the minute.


def test_robust_z_ignores_dropped_features_and_handles_zero_mad():
    df = long_feats()
    det = fitted(df)
    assert not set(LADDER_DROP) & set(det.cols)
    base = det.score(df)
    d = df.copy()
    d["f_trade_usd"] = 1e9                     # This feature is dropped, so it has no effect.
    np.testing.assert_array_equal(det.score(d), base)
    d.loc[900, "f_ret_1s"] = 50.0             # The MAD is 0, so the mean-AD fallback gives a large but finite z.
    z = det.score(d)[900]
    assert np.isfinite(z) and z > 10


# ---------------------------------------------------------------- Isolation Forest

def test_iforest_transform_logs_only_unbounded_features():
    feats = compute_features(synthetic_raw(), TICK)
    det = DETECTORS["iforest_t100_s256"]().fit(feats[feats["score_point"]])
    x, raw = det.transform(feats), feats[det.cols].to_numpy(float)
    bounded = ~det.transform.log
    assert {c for c, b in zip(det.cols, bounded) if b} == {
        c for c in det.cols if c.startswith(("f_imbalance_", "f_trade_imb_", "f_depth5_"))}
    np.testing.assert_array_equal(x[:, bounded], raw[:, bounded])
    log = det.transform.log
    ok = np.isfinite(raw[:, log])
    assert (np.sign(x[:, log][ok]) == np.sign(raw[:, log][ok])).all()     # The sign is kept.
    col = det.cols.index("f_trade_usd_10")                                       # The transform is monotone.
    order = np.argsort(raw[:, col])
    v = x[order, col]
    assert (np.diff(v[np.isfinite(v)]) >= 0).all()


def test_iforest_ranks_an_extreme_row_above_typical_ones():
    feats = compute_features(synthetic_raw(), TICK)
    det = DETECTORS["iforest_t100_s256"]().fit(feats[feats["score_point"]])
    full = feats["score_point"] & feats.filter(like="f_").notna().all(axis=1)
    i = int(np.flatnonzero(full.to_numpy())[-1])
    typical = np.nanmedian(det.score(feats))
    odd = feats.copy()
    odd.loc[i, ["f_trade_usd_10", "f_rv_30", "f_cancel_usd_10"]] *= 1_000
    assert det.score(odd)[i] > typical
    assert det.score(odd)[i] > det.score(feats)[i]


def test_iforest_is_frozen_and_reproducible():
    feats = compute_features(synthetic_raw(), TICK)
    train = feats[feats["score_point"]]
    a = DETECTORS["iforest_t100_s256"]().fit(train).score(feats)
    b = DETECTORS["iforest_t100_s256"]().fit(train).score(feats)
    np.testing.assert_array_equal(a, b)                    # The seed is fixed.


@pytest.mark.parametrize("copied", [False, True])
@pytest.mark.parametrize("name", sorted(DETECTORS))
def test_scoring_never_changes_the_feature_table(name, copied):
    """Detectors share one feature table in run.py, so none of them may write into it.

    Both memory layouts are tried, because with pandas 3, to_numpy() on a copied
    frame can return a writable view, so an in-place edit would corrupt the table.
    """
    feats, det = fitted_on_synthetic(name)
    if copied:
        feats = feats.copy()
    before = feats.copy(deep=True)
    det.score(feats)
    pd.testing.assert_frame_equal(feats, before)



def test_robust_z_scale_type_is_fixed_per_feature_on_train():
    """A feature whose training MAD is 0 keeps a mean-AD scale, even in a window
    where more than half of the values are tiny but non-zero (so its MAD there
    is positive but tiny). Deciding this per window made 1 s returns score a z
    of about 200 on validation."""
    df = long_feats()                                   # f_ret_1s is exactly 0 80% of the time, so its training MAD is 0.
    det = fitted(df)
    assert det.use_meanad[det.cols.index("f_ret_1s")]
    busy = df.copy()
    rng = np.random.default_rng(2)
    busy["f_ret_1s"] = np.where(rng.random(len(busy)) < 0.6, 1e-3 * rng.choice([-1, 1], len(busy)),
                                rng.normal(size=len(busy)))   # 60% tiny moves, so the window's MAD is about 1e-3.
    busy.loc[900, "f_ret_1s"] = 1.0                    # An ordinary-sized value.
    z = det.score(busy)[900]
    assert z < 5, z                                    # A per-window MAD would give about 1,000 (or the floor).



# ---------------------------------------------------------------- BOCPD

class SmallBOCPD(BOCPD):
    """The same algorithm with short windows, so that a small table holds several blocks."""
    LOOKBACK = 120
    RMAX = 120


def one_feature(values: np.ndarray, clean: np.ndarray | None = None) -> pd.DataFrame:
    n = len(values)
    return pd.DataFrame({"f_a": values, "src_row": np.arange(n) + 7,
                         "score_point": np.ones(n, bool) if clean is None else clean})


def fitted_bocpd(df, gap=300):
    return SmallBOCPD(gap).fit(df[df["score_point"]])


def test_bocpd_predictive_is_the_student_t():
    from scipy import stats
    det = SmallBOCPD(300)
    mu = np.array([[0.0], [0.4], [-1.2]])
    beta = np.array([[1.0], [2.5], [0.3]])
    x = np.array([0.7])
    got = det.log_predictive(x, mu, beta, np.arange(3))[:, 0]
    for r in range(3):
        k, a = det.KAPPA0 + r, det.ALPHA0 + r / 2
        want = stats.t.logpdf(0.7, df=2 * a, loc=mu[r, 0], scale=np.sqrt(beta[r, 0] * (k + 1) / (a * k)))
        assert got[r] == pytest.approx(want)


def test_bocpd_flags_a_mean_shift_soon_after_it_and_not_before():
    rng = np.random.default_rng(0)
    v = rng.normal(size=1_000)
    v[700:] += 6.0                                   # A clear regime change at row 700.
    df = one_feature(v)
    score = fitted_bocpd(df).score(df)
    p_recent = 1 - np.exp(-score)                     # The score is -log P(no change in the last 10 s).
    calm = p_recent[400:690]                         # A lone 3-sigma draw can spike briefly,
    assert np.nanmedian(calm) < 0.05 and np.nanpercentile(calm, 95) < 0.5   # but calm periods stay low.
    assert np.nanmax(p_recent[700:715]) > 0.9        # Detected within a few seconds.


def test_bocpd_is_causal_and_ignores_excluded_rows():
    rng = np.random.default_rng(1)
    clean = rng.random(1_000) > 0.1
    df = one_feature(rng.normal(size=1_000), clean)
    det = fitted_bocpd(df)
    full = det.score(df)
    for start, stop in ((0, 613), (300, 1000), (377, 801)):
        part = det.score(df.iloc[start:stop])
        kept = np.isfinite(part)
        assert kept.sum() > 0
        np.testing.assert_array_equal(part[kept], full[start:stop][kept])
    d = df.copy()
    d.loc[~clean, "f_a"] = 1e6                       # Values on excluded rows are never used.
    np.testing.assert_array_equal(det.score(d), full)
    assert np.isnan(full[~clean]).all()



def test_score_last_equals_the_full_score_for_block_detectors():
    """The speed test times score_last(), so it must give exactly score()[-1]."""
    rng = np.random.default_rng(3)
    clean = rng.random(1_000) > 0.1
    df = one_feature(rng.normal(size=1_000), clean)
    for det in (fitted_bocpd(df), fitted(long_feats())):
        data = df if isinstance(det, BOCPD) else long_feats()
        full = det.score(data)
        for k in (400, 437, 480, 659, 999):
            last = det.score_last(data.iloc[:k + 1])
            assert (np.isnan(last) and np.isnan(full[k])) or last == full[k], (type(det).__name__, k)


# ---------------------------------------------------------------- incremental rescoring

def test_changed_rows_ignores_rounding_noise_but_not_real_changes():
    rng = np.random.default_rng(4)
    a = rng.normal(size=(50, 3)) * [1.0, 1e6, 1e-3]
    a[5, 0], a[6, 1] = np.nan, -np.inf
    b = a.copy()
    b[10] += 1e-12 * np.nanmax(np.where(np.isfinite(a), np.abs(a), np.nan), axis=0)   # Noise far below 1e-9.
    b[11, 2] = 0.0 if a[11, 2] != 0 else 1.0         # A real change on the smallest-scale column.
    b[12, 1] += 1e-6 * 1e6                           # Small, but well above 1e-9 of the column maximum.
    b[5, 0] = 0.0                                    # NaN becomes a value.
    b[20, 0] = np.nan                                # A value becomes NaN.
    b[6, 1] = 1.0                                    # inf becomes a value. inf never sets the scale.
    assert changed_rows(a, b).tolist() == [5, 6, 11, 12, 20]
    assert changed_rows(a, a.copy()).size == 0


@pytest.mark.parametrize("kind", ["robust_z", "bocpd"])
def test_rescore_changed_equals_full_rescoring(kind):
    rng = np.random.default_rng(5)
    if kind == "robust_z":
        df = long_feats()
        det = fitted(df)
    else:
        df = one_feature(rng.normal(size=1_000), rng.random(1_000) > 0.1)
        det = fitted_bocpd(df)
    base = det.score(df)
    inj = df.copy()
    inj.loc[[300, 301, 700], "f_a"] += 5.0                                   # A real change.
    inj.loc[50:, "f_a"] += inj["f_a"].abs().max() * 1e-12                    # A drift the size of rounding noise.
    got = rescore_changed(det, base, df, inj)
    np.testing.assert_array_equal(got[:300], base[:300])                     # Noise alone means nothing is rescored.
    assert np.allclose(got, det.score(inj), rtol=1e-9, equal_nan=True)      # Equal, apart from the ignored noise.
    assert not np.allclose(got, base, equal_nan=True)                       # The real change gets through.
