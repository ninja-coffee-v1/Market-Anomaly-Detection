"""Tests for synthetic anomaly injection (src/labels/inject.py).

These use the synthetic order book from test_features, so no downloaded data is
needed. It has a recording gap at GAP_ROW, restart warm-ups and a stall at rows
150-159.
"""

import numpy as np
import pandas as pd
import pytest

from src.features.build import _level_arrays, compute_features
from src.labels.inject import (DURATION, POST_WINDOW, apply_injections, candidate_sites, draw_sites,
                               jump_ticks, removal_fraction)
from src.ingest.load import WARMUP_ROWS
from tests.test_features import GAP_ROW, STALL, TICK, synthetic_raw

T0 = 110   # A clean site: past the warm-up and 60 s, before the stall, in the same segment.


def one(typ, side="asks", magnitude=0.5, sign=1, start=T0):
    return pd.DataFrame([{"type": typ, "side": side, "magnitude": magnitude, "sign": sign,
                          "start_src_row": start, "n_rows": DURATION[typ]}])


@pytest.mark.parametrize("typ", ["depth_withdrawal", "trade_burst", "liquidity_collapse"])
def test_injection_only_touches_its_window(typ):
    raw = synthetic_raw()
    out = apply_injections(raw, one(typ, side="both" if typ == "liquidity_collapse" else "asks"), TICK)
    changed = (out != raw).any(axis=1).to_numpy().nonzero()[0]
    assert changed.min() >= T0
    assert changed.max() <= T0 + DURATION[typ]   # The window, plus the row where the depth returns.


def test_injection_never_changes_features_before_it():
    raw = synthetic_raw()
    log = pd.concat([one("depth_withdrawal"), one("trade_burst", start=T0 + 20), one("price_jump", start=T0 + 30)])
    before = compute_features(raw, TICK).iloc[:T0]
    after = compute_features(apply_injections(raw, log, TICK), TICK).iloc[:T0]
    cols = [c for c in before.columns if c.startswith("f_")]
    pd.testing.assert_frame_equal(before[cols], after[cols])


def test_depth_withdrawal_removes_the_fraction_and_logs_flows():
    raw = synthetic_raw()
    out = apply_injections(raw, one("depth_withdrawal", side="bids", magnitude=0.8), TICK)
    win = slice(T0, T0 + DURATION["depth_withdrawal"])
    for k in range(5):
        np.testing.assert_allclose(out[f"bids_notional_{k}"].iloc[win], 0.2 * raw[f"bids_notional_{k}"].iloc[win],
                                   rtol=0, atol=0.005)              # Rounded to the cent.
    assert (out[[f"asks_notional_{k}" for k in range(15)]] == raw[[f"asks_notional_{k}" for k in range(15)]]).all().all()
    # The pulled flow is exactly what was taken away, so the book and the flows stay consistent.
    removed = sum(raw[f"bids_notional_{k}"].iat[T0] - out[f"bids_notional_{k}"].iat[T0] for k in range(5))
    assert removed == pytest.approx(0.8 * sum(raw[f"bids_notional_{k}"].iat[T0] for k in range(5)), abs=0.03)
    assert out["cancel_usd"].iat[T0] == pytest.approx(raw["cancel_usd"].iat[T0] + removed)


def test_near_total_collapse_empties_the_best_level_and_widens_the_spread():
    """What is left is rounded to the cent, so a removal that would leave a dust amount
    empties the level. The effective spread then widens to the next occupied levels."""
    raw = synthetic_raw()
    before = compute_features(raw, TICK)
    out = apply_injections(raw, one("liquidity_collapse", side="both", magnitude=1 - 1e-10), TICK)
    win = slice(T0, T0 + DURATION["liquidity_collapse"])
    assert (out["bids_notional_0"].iloc[win] == 0).all() and (out["asks_notional_0"].iloc[win] == 0).all()
    after = compute_features(out, TICK)
    assert (after["f_eff_spread_ticks"].iloc[win] > before["f_eff_spread_ticks"].iloc[win]).all()
    assert (after["f_best_level_empty"].iloc[win] == 1).all()


def test_a_remainder_of_half_a_cent_or_more_keeps_the_level():
    raw = synthetic_raw()
    raw.loc[:, "bids_notional_0"] = 1000.0
    out = apply_injections(raw, one("liquidity_collapse", side="both", magnitude=1 - 1e-5), TICK)
    assert (out["bids_notional_0"].iloc[T0:T0 + DURATION["liquidity_collapse"]] == 0.01).all()   # $0.01 left


def test_trade_burst_hits_the_named_side():
    raw = synthetic_raw()
    out = apply_injections(raw, one("trade_burst", side="asks", magnitude=1e5), TICK)   # Hitting the asks means buying.
    win = slice(T0, T0 + DURATION["trade_burst"])
    np.testing.assert_allclose(out["buys"].iloc[win], raw["buys"].iloc[win] + 1e5)
    assert (out["sells"] == raw["sells"]).all()


def test_price_jump_shifts_every_price_by_whole_ticks_until_the_gap():
    raw = synthetic_raw()
    out = apply_injections(raw, one("price_jump", magnitude=0.001, sign=-1), TICK)
    k = jump_ticks(raw["midpoint"].iat[T0], -1, 0.001, TICK)
    assert k == -round(raw["midpoint"].iat[T0] * -np.expm1(-0.001) / TICK)   # 0.001 at about $50k is about -5,000 ticks.
    jumped = slice(T0, GAP_ROW)
    np.testing.assert_allclose(out["midpoint"].iloc[jumped], raw["midpoint"].iloc[jumped] + k * TICK, rtol=1e-15)
    assert (out.iloc[GAP_ROW:] == raw.iloc[GAP_ROW:]).all().all()      # The jump stops at the gap.
    assert (out.iloc[:T0] == raw.iloc[:T0]).all().all()
    assert (out["spread"] == raw["spread"]).all()
    for side in ("bids", "asks"):
        px0, usd0, q0 = _level_arrays(raw, side, TICK)
        px1, usd1, q1 = _level_arrays(out, side, TICK)
        assert (px1[jumped] == px0[jumped] + k).all()                  # Every level moves by exactly k ticks.
        np.testing.assert_allclose(q1, q0, rtol=1e-12)                 # The coin quantities are kept.
    feats = compute_features(out, TICK)
    assert feats["f_ret_1s"].iat[T0] == pytest.approx(-0.001 + compute_features(raw, TICK)["f_ret_1s"].iat[T0], abs=1e-6)


def test_price_jump_leaves_tick_features_unchanged_after_it():
    """Off-grid prices used to change the tick-rounded features for the rest of the segment."""
    raw = synthetic_raw()
    before = compute_features(raw, TICK)
    after = compute_features(apply_injections(raw, one("price_jump", magnitude=0.001, sign=1), TICK), TICK)
    for col in ("f_eff_spread_ticks", "f_spread_ticks", "f_best_level_empty"):
        pd.testing.assert_series_equal(before[col], after[col])
    later = slice(T0 + 1, None)    # The jump row has genuine OFI, and afterwards only the USD conversion changes.
    for col in ("f_ofi_l0", "f_ofi_l5"):
        np.testing.assert_allclose((after[col] / after["mid"]).iloc[later], (before[col] / before["mid"]).iloc[later],
                                   rtol=1e-9)


def test_removal_fraction_reaches_the_target_ratio():
    raw = synthetic_raw()
    frac = removal_fraction(raw, T0, "depth_withdrawal", "bids", target_ratio=0.1)
    cols = [f"bids_notional_{k}" for k in range(5)]
    depth = raw[cols].sum(axis=1).to_numpy()
    assert depth[T0] * (1 - frac) == pytest.approx(0.1 * np.median(depth[:T0]))


def test_sites_are_clean_and_spaced():
    raw = synthetic_raw()
    mask = np.ones(len(raw), dtype=bool)
    longest = max(DURATION.values())
    sites = candidate_sites(raw, mask, longest)
    assert len(sites) > 0
    rsr, excl = raw["rows_since_restart"].to_numpy(), raw["exclude"].to_numpy()
    for p in sites:
        assert rsr[p] >= WARMUP_ROWS + 61                               # The trailing features exist.
        assert not excl[p: p + longest + 1].any()                       # No warm-up or stall copy.
        assert rsr[p + longest + POST_WINDOW] == rsr[p] + longest + POST_WINDOW   # No gap afterwards.
    assert not any(STALL.start - longest <= p < STALL.stop for p in sites)   # The stall is avoided.


def test_drawn_sites_respect_spacing():
    raw = synthetic_raw()
    sites = candidate_sites(raw, np.ones(len(raw), dtype=bool), max(DURATION.values()))
    # Row ids are scaled by 100, so that the 900 s minimum spacing equals 9 rows of this small book.
    chosen = draw_sites(np.random.default_rng(0), sites, 5, raw["src_row"].to_numpy() * 100)
    assert len(chosen) >= 2
    assert all(b - a >= 9 for a, b in zip(chosen, chosen[1:]))


def test_factor_one_equals_medium_and_scaling_rules():
    from src.labels.inject import factor_target
    strengths = {"depth_withdrawal": {"medium": 0.01}, "liquidity_collapse": {"medium": 0.005},
                 "trade_burst": {"medium": 5e5}, "price_jump": {"medium": 6e-4}}
    for typ in strengths:
        assert factor_target(strengths, typ, 1) == pytest.approx(strengths[typ]["medium"])
    assert factor_target(strengths, "trade_burst", 2) == pytest.approx(1e6)         # Sizes scale linearly.
    assert factor_target(strengths, "price_jump", 0.5) == pytest.approx(3e-4)
    assert factor_target(strengths, "depth_withdrawal", 2) == pytest.approx(1e-4)   # Ratios scale on a log scale.


def test_scale_plan_keeps_sites_sides_and_signs():
    from src.labels.inject import scale_plan
    raw = synthetic_raw()
    strengths = {"depth_withdrawal": {"medium": 0.1}, "liquidity_collapse": {"medium": 0.1},
                 "trade_burst": {"medium": 1e5}, "price_jump": {"medium": 1e-3}}
    plan = pd.concat([one("depth_withdrawal", side="bids"), one("price_jump", sign=-1, start=T0 + 20)],
                     ignore_index=True)
    swept = scale_plan(raw, plan, strengths, [0.5, 1, 2])
    assert len(swept) == 3 * len(plan)
    for _, g in swept.groupby("factor"):
        pd.testing.assert_frame_equal(g[["start_src_row", "type", "side", "sign"]].reset_index(drop=True),
                                      plan[["start_src_row", "type", "side", "sign"]])
    jump = swept[swept["type"] == "price_jump"].set_index("factor")["magnitude"]
    assert jump[2] == pytest.approx(2 * jump[1])
    depth = swept[swept["type"] == "depth_withdrawal"].set_index("factor")["magnitude"]
    assert depth[0.5] < depth[1] < depth[2]            # A bigger factor removes more depth.
