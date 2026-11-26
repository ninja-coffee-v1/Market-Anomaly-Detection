"""Tests for the evaluation harness (src/evaluate/).

Each rule the harness fixes in advance has a test that a plausible wrong
implementation would fail: the refractory period, the budget, the detection
window's edges, lead times, the lift arithmetic, and detector causality.
"""

import numpy as np
import pandas as pd
import pytest

from src.evaluate import harness as H
from src.evaluate.detectors import DETECTORS
from src.features.build import compute_features
from tests.test_features import TICK, synthetic_raw


# ---------------------------------------------------------------- alerts

def test_refractory_suppresses_a_run_but_not_a_later_event():
    t = np.arange(100.0)
    score = np.zeros(100)
    score[10:50] = 1.0          # 40 s above threshold
    valid = np.ones(100, dtype=bool)
    assert H.alert_rows(score, valid, t, 1.0).tolist() == [10, 40]   # 40 = 10 + 30, allowed again


def test_alerts_never_on_invalid_rows_or_nan_scores():
    t = np.arange(10.0)
    score = np.array([np.nan, 5, 5, 0, 0, 0, 0, 0, 0, 0])
    valid = np.array([True, False, True] + [True] * 7)
    assert H.alert_rows(score, valid, t, 1.0).tolist() == [2]


def test_refractory_is_in_seconds_not_rows():
    t = np.array([0.0, 1, 2, 100, 101])     # a gap between rows 2 and 3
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
    score[np.arange(0, n, 600)] = 5.0      # 288 tied, well-separated events
    score[np.arange(300, 300 + 18 * 600, 600)] = 6.0 + np.arange(18)   # 18 distinct higher ones
    thr = H.fit_threshold(score, valid, t, 20)
    assert thr == 6.0 and len(H.alert_rows(score, valid, t, thr)) == 18   # 18 is closer to 20 than 306


# ---------------------------------------------------------------- synthetic matching

def test_detection_window_edges():
    log = pd.DataFrame({"start_src_row": [1000], "n_rows": [5]})   # window rows 1000-1004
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
    # 2 hours; base rate 10/200 = 5%; alerts 4, of which 2 followed by a burst -> 50% -> lift 10
    hours = pd.DataFrame({"n": [100, 100], "b": [5, 5], "a": [2, 2], "ab": [1, 1]})
    out = H.lift(hours, H.boot_index(len(hours)))
    assert out["point"] == pytest.approx(10.0)
    assert out["ci95"] == pytest.approx([10.0, 10.0])   # identical hours: no spread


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
    marker[:100] = True                          # 1% of rows
    alerts = np.r_[np.arange(10), np.arange(5000, 5010)]   # half the alerts on the marker
    out = H.artefact_check({"m": marker}, alerts, np.ones(n, bool))["m"]
    assert out["flag"] and out["enrichment"] == pytest.approx(50)
    out = H.artefact_check({"m": marker}, np.arange(5000, 5020), np.ones(n, bool))["m"]
    assert not out["flag"]


# ---------------------------------------------------------------- detectors

@pytest.mark.parametrize("name", sorted(DETECTORS))
def test_detector_is_causal(name):
    """Scoring a truncated table must not change the scores of the rows kept."""
    feats = compute_features(synthetic_raw(), TICK)
    det = DETECTORS[name]().fit(feats[feats["score_point"]])
    full = det.score(feats)
    for cut in (120, 250, 330):
        np.testing.assert_array_equal(det.score(feats.iloc[:cut]), full[:cut])


@pytest.mark.parametrize("name", sorted(DETECTORS))
def test_detector_scores_every_clean_row(name):
    feats = compute_features(synthetic_raw(), TICK)
    det = DETECTORS[name]().fit(feats[feats["score_point"]])
    score = det.score(feats)
    assert len(score) == len(feats)
    clean = feats["score_point"] & feats["f_rv_30"].notna()
    assert np.isfinite(score[clean.to_numpy()]).all()
