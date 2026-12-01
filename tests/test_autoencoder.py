"""Tests for the convolutional autoencoder (src/evaluate/autoencoder.py, ladder step 4).

These use a 3,000-row table with stall-like excluded stretches and a recording
restart, so that windows of several sizes fit. The 400-row synthetic book in
test_features is too short for most of them.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from src.evaluate.autoencoder import SCORE_ROWS, ConvAutoencoder   # noqa: E402

N, RESTART = 3_000, 1_700
W = 30
WARMUP = 20              # Shorter than the 2W span limit, so only the one-segment rule stops windows crossing it.
LONG_GAP = slice(2_200, 2_240)   # 40 excluded rows, so windows across it would span more than 2W.


def table(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    src = np.arange(N) + 11                                   # Not aligned with the start of the table.
    rsr = np.where(np.arange(N) < RESTART, np.arange(N) + 500, np.arange(N) - RESTART)
    ar = np.zeros((N, 3))
    for i in range(1, N):                                     # A smooth series that can be learnt.
        ar[i] = 0.9 * ar[i - 1] + rng.normal(size=3)
    df = pd.DataFrame({"f_a": ar[:, 0], "f_b": ar[:, 1], "f_imbalance_l0": np.tanh(ar[:, 2] / 3),
                       "src_row": src, "rows_since_restart": rsr})
    stalls = np.zeros(N, bool)
    for s in range(100, N, 129):                              # Stall copies every 129 rows, each 10 rows long.
        stalls[s:s + 10] = True
    stalls[LONG_GAP] = True
    df["score_point"] = ~stalls
    df.loc[RESTART:RESTART + WARMUP - 1, ["f_a", "f_b"]] = np.nan     # The warm-up after the restart.
    return df


@pytest.fixture(scope="module")
def fitted():
    df = table()
    return df, ConvAutoencoder(W, 4).fit(df[df["score_point"]]), ConvAutoencoder(W, 4).fit(df[df["score_point"]])


def test_windows_skip_excluded_rows_and_never_cross_a_restart(fitted):
    df, det, _ = fitted
    _, valid, ends = det._windows(df)
    src, rsr = df["src_row"].to_numpy(), df["rows_since_restart"].to_numpy()
    assert df["score_point"].to_numpy()[valid].all()
    for k in ends:
        rows = valid[k - W + 1:k + 1]                          # The window's W rows.
        assert len(rows) == W and src[rows[-1]] - src[rows[0]] <= 2 * W - 1
        assert rsr[rows[-1]] - rsr[rows[0]] == src[rows[-1]] - src[rows[0]]   # Within one segment.
    score = det.score(df)
    after = np.arange(RESTART, RESTART + WARMUP + W - 1)       # The warm-up, then fewer than W valid rows in this segment.
    assert np.isnan(score[after]).all()
    gap_end = LONG_GAP.stop
    assert np.isnan(score[gap_end:gap_end + W - 1]).all()      # Windows reaching back over the gap are too long.
    assert np.isfinite(score[gap_end + W - 1])                 # The first window entirely after it.
    assert np.isnan(score[~df["score_point"].to_numpy()]).all()
    assert np.isfinite(score[RESTART + WARMUP + W:]).sum() > 1000


def test_score_is_the_error_over_the_last_rows(fitted):
    import torch
    df, det, _ = fitted
    x, valid, ends = det._windows(df)
    k = ends[len(ends) // 2]
    w = torch.from_numpy(x[k - W + 1:k + 1].T[None].copy())
    with torch.inference_mode():
        err = ((det.model(w) - w)[0, :, -SCORE_ROWS:] ** 2).double().mean().item()
    assert det.score(df)[valid[k]] == pytest.approx(err, rel=1e-6)


def test_autoencoder_is_exactly_causal_at_any_cut(fitted):
    """The scores of a slice equal the full-table scores wherever the slice holds the history."""
    df, det, _ = fitted
    full = det.score(df)
    for start, stop in ((0, 700), (0, 1_751), (250, 3_000), (1_000, 2_413), (1_640, 2_000)):
        part = det.score(df.iloc[start:stop])
        kept = np.isfinite(part)
        assert kept.sum() > 50
        np.testing.assert_array_equal(part[kept], full[start:stop][kept])
        # Rows whose whole span is inside the slice are all scored, as in the full table.
        inside = np.arange(start + det.history, stop) - start
        np.testing.assert_array_equal(np.isnan(part[inside]), np.isnan(full[start:stop][inside]))


def test_score_last_equals_the_full_score(fitted):
    df, det, _ = fitted
    full = det.score(df)
    for k in (400, 437, 1_234, 2_999):
        last = det.score_last(df.iloc[:k + 1])
        assert (np.isnan(last) and np.isnan(full[k])) or last == full[k], k


def test_fit_is_reproducible_and_seeded(fitted):
    df, det, again = fitted
    np.testing.assert_array_equal(det.score(df), again.score(df))
    other = ConvAutoencoder(W, 4, seed=1).fit(df[df["score_point"]])
    assert not np.allclose(det.score(df), other.score(df), equal_nan=True)


def test_an_unusual_last_few_seconds_score_high(fitted):
    df, det, _ = fitted
    base = det.score(df)
    t = 2_500
    bumped = df.copy()
    bumped.loc[t - 4:t, "f_a"] += 25.0                         # A 5 s spike of about 10 standard deviations of the series.
    score = det.score(bumped)
    assert (score[t:t + 6] > np.nanmax(base)).all()           # Above every normal row while it is among the last rows.
    assert (score[t + 15:t + 20] < np.nanpercentile(base, 99)).all()   # Back to normal once it has left them.
    np.testing.assert_array_equal(score[:t - 4], base[:t - 4])  # Nothing earlier changes.


def test_fit_refuses_too_few_windows():
    df = table().iloc[:35]                                     # 6 windows.
    with pytest.raises(ValueError, match="training windows"):
        ConvAutoencoder(W, 4).fit(df[df["score_point"]])
