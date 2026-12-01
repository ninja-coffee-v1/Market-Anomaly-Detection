"""Lookahead and window-rule tests for src/features/build.py.

Run from the repo root with:  python -m pytest

These use a small synthetic order book, so no downloaded data is needed. It has
a recording gap at GAP_ROW, restart warm-ups and a stall of repeated rows.
"""

import numpy as np
import pandas as pd
import pytest

from src.features.build import N_LEVELS, compute_features
from src.ingest.load import WARMUP_ROWS

N_ROWS = 400
GAP_ROW = 200                 # The first row after a recording gap.
STALL = range(150, 160)       # Rows that repeat row 149 exactly.
TICK = 0.01


def synthetic_raw(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mid = 50_000 * np.exp(np.cumsum(rng.normal(0, 1e-4, N_ROWS)))
    raw = {
        "src_row": np.arange(N_ROWS),
        "system_time": pd.date_range("2021-04-10", periods=N_ROWS, freq="s", tz="UTC"),
        "midpoint": mid,
        "spread": np.full(N_ROWS, TICK),
        "buys": rng.exponential(1_000, N_ROWS),
        "sells": rng.exponential(1_000, N_ROWS),
        "limit_usd": rng.exponential(5_000, N_ROWS),
        "cancel_usd": rng.exponential(5_000, N_ROWS),
    }
    for side, sign in (("bids", -1), ("asks", 1)):
        for k in range(N_LEVELS):
            raw[f"{side}_distance_{k}"] = sign * (0.5 + k) * TICK / mid
            raw[f"{side}_notional_{k}"] = rng.exponential(10_000, N_ROWS)
    df = pd.DataFrame(raw)

    data_cols = [c for c in df.columns if c not in ("src_row", "system_time")]
    df.loc[list(STALL), data_cols] = df.loc[STALL.start - 1, data_cols].to_numpy()

    rsr = np.where(np.arange(N_ROWS) < GAP_ROW, np.arange(N_ROWS), np.arange(N_ROWS) - GAP_ROW)
    df["rows_since_restart"] = rsr
    df["warmup"] = rsr < WARMUP_ROWS
    df["repeated"] = df["src_row"].isin(STALL)
    df["exclude"] = df["warmup"] | df["repeated"]
    df["secs_since_4h"] = np.arange(N_ROWS) % 14_400
    return df


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("f_")]


def assert_same(a: pd.DataFrame, b: pd.DataFrame, cols: list[str]) -> None:
    pd.testing.assert_frame_equal(a[cols].reset_index(drop=True), b[cols].reset_index(drop=True))


def test_features_do_not_use_future_rows():
    raw = synthetic_raw()
    full = compute_features(raw, TICK)
    cut = 300
    truncated = compute_features(raw.iloc[:cut], TICK)
    assert_same(full.iloc[:cut], truncated, feature_cols(full))


def test_features_unchanged_when_future_rows_change():
    raw = synthetic_raw()
    t = 280
    changed = raw.copy()
    changed.loc[t + 1:, ["midpoint", "buys", "bids_notional_0"]] *= 1.5
    assert_same(compute_features(raw, TICK).iloc[: t + 1], compute_features(changed, TICK).iloc[: t + 1],
                feature_cols(compute_features(raw, TICK)))


def test_labels_do_not_use_past_rows():
    raw = synthetic_raw()
    t = 300
    changed = raw.copy()
    changed.loc[: t - 1, "midpoint"] *= 1.5   # Change everything before t.
    labels = [c for c in compute_features(raw, TICK).columns if c.startswith("y_")]
    assert_same(compute_features(raw, TICK).iloc[t:], compute_features(changed, TICK).iloc[t:], labels)


def test_features_never_reach_across_a_gap():
    raw = synthetic_raw()
    changed = raw.copy()
    changed.loc[: GAP_ROW - 1, ["midpoint", "buys", "sells", "asks_notional_0"]] *= 1.5
    after = slice(GAP_ROW, None)
    cols = feature_cols(compute_features(raw, TICK))
    assert_same(compute_features(raw, TICK).iloc[after], compute_features(changed, TICK).iloc[after], cols)


def test_labels_never_reach_across_a_gap():
    out = compute_features(synthetic_raw(), TICK)
    for h in (10, 30, 60):
        before_gap = out.iloc[GAP_ROW - h: GAP_ROW]
        assert before_gap[f"y_rv_fwd_{h}"].isna().all()
        # The label is still defined for the last row whose window ends before the gap.
        assert not np.isnan(out[f"y_rv_fwd_{h}"].iloc[GAP_ROW - h - 1])


def test_no_features_during_warmup():
    out = compute_features(synthetic_raw(), TICK)
    warm = out["rows_since_restart"] < WARMUP_ROWS
    assert out.loc[warm, feature_cols(out)].isna().all().all()


def test_stall_copies_contribute_no_flow():
    raw = synthetic_raw()
    out = compute_features(raw, TICK)
    stall = out["src_row"].isin(STALL)
    assert (out.loc[stall, "f_trade_usd"] == 0).all()
    assert (out.loc[stall, "f_cancel_usd"] == 0).all()
    assert (out.loc[stall, "f_ret_1s"] == 0).all()     # The book state is carried forward.
    assert (out.loc[stall, "f_ofi_l0"] == 0).all()
    # A 10 s window mixing real rows (146-149) and stall copies (150-155) should
    # count the real snapshot before the stall (row 149) once, not 7 times.
    t = STALL.start + 5
    expected = (raw["buys"] + raw["sells"]).iloc[t - 9: STALL.start].sum()
    assert out["f_trade_usd_10"].iloc[t] == pytest.approx(expected)
    assert expected > 0


def test_excluded_rows_are_not_score_points():
    out = compute_features(synthetic_raw(), TICK)
    assert not out.loc[out["exclude"], "score_point"].any()
    assert out.loc[~out["exclude"], "score_point"].all()


def test_features_of_a_slice_match_the_full_table():
    """A slice taken from the middle, whose index does not start at 0, must give
    the same features once its rows have a full history. The evaluation's speed
    test rebuilds features this way, and label-aligned pandas assignment once
    filled every rolling feature with NaN here."""
    raw = synthetic_raw()
    full = compute_features(raw, TICK)
    part = compute_features(raw.iloc[230:], TICK)      # Inside the segment after the gap.
    rows = slice(330 - 230, None)                       # At least 60 rows of history inside the slice.
    cols = feature_cols(full)
    assert part.iloc[rows][cols].notna().any().all()
    assert_same(full.iloc[330:], part.iloc[rows], cols)
