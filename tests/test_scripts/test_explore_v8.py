"""Tests for scripts/explore_v8.py: tenors, the rolling window, the ensemble, the books, per-month scaling and the break-even spread."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "explore_v8.py"
T = pd.Timestamp


@pytest.fixture(scope="module")
def ex():
    spec = importlib.util.spec_from_file_location("explore_v8", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frame(score, gross, day="2010-01-15", **extra):
    n = len(score)
    return pd.DataFrame({"signal_date": T(day), "s": np.asarray(score, dtype="float64"), "gross": np.asarray(gross, dtype="float64"),
                         "premium": 10.0, "half_spread": 0.0, "hedge_cost_per_bp": 0.0, **extra})


def test_the_tenor_is_set_for_the_straddle_picker_and_put_back(ex):
    before = ex.bt.TARGET_DAYS
    with ex.tenor(60):
        assert ex.bt.TARGET_DAYS == 60
    assert ex.bt.TARGET_DAYS == before


def test_a_signal_day_is_tradable_only_if_its_straddle_can_expire_within_the_data(ex):
    days = pd.DatetimeIndex([T("2025-01-17"), T("2025-02-21"), T("2025-03-21")])
    assert ex.tradable(days, 30).tolist() == days[:2].tolist()            # +41 days, the walk-forward's window
    assert ex.tradable(days, 60).tolist() == days[:1].tolist()            # +71 days


def test_the_rolling_window_keeps_only_the_last_years(ex):
    rows = pd.DataFrame({"signal_date": pd.to_datetime(["2003-12-31", "2004-01-02", "2007-06-01"])})
    assert ex.window(rows, T("2008-01-01"), 4)["signal_date"].tolist() == [T("2004-01-02"), T("2007-06-01")]


def test_the_ensemble_averages_each_days_ranks(ex):
    f = pd.DataFrame({"signal_date": T("2010-01-15"), "a": [1.0, 2.0, 3.0], "b": [30.0, 20.0, 10.0]})
    assert ex.ensemble(f, "a", "b").tolist() == pytest.approx([2 / 3, 2 / 3, 2 / 3])


def test_books_weigh_long_short_and_the_capped_short_side(ex):
    w = ex.book_weights(frame(np.arange(10.0), np.zeros(10)), "s")
    assert np.flatnonzero(w["top10"]).tolist() == [9] and np.flatnonzero(w["top20"]).tolist() == [8, 9]
    assert np.flatnonzero(w["top33"]).tolist() == [6, 7, 8, 9]
    assert w["short20"][:2].tolist() == [-0.5, -0.5]
    assert w["ls75"][9] == pytest.approx(0.375) and w["ls75"][0] == pytest.approx(-0.125)
    assert np.abs(w["ls50"]).sum() == pytest.approx(1.0) and w["buy_all"].sum() == pytest.approx(1.0)


def test_the_threshold_book_buys_every_name_predicted_to_make_money_and_is_flat_otherwise(ex):
    t = pd.concat([frame([0.02, -0.01, 0.05], [1.0, 1.0, 1.0]), frame([-0.1, -0.2], [1.0, 1.0], day="2010-02-19")], ignore_index=True)
    w = ex.threshold_weights(t, "s")
    assert w.tolist() == [0.5, 0.0, 0.5, 0.0, 0.0]
    s = ex.book_series(t, w, "none", 30, flat_months=True)
    assert s.tolist() == pytest.approx([0.1, 0.0])                       # the flat month counts as zero


def test_returns_are_scaled_to_one_month_by_the_tenor(ex):
    t = frame([1.0, 2.0], [1.0, 1.0])
    w = np.array([0.5, 0.5])
    assert ex.book_series(t, w, "none", 30).iloc[0] == pytest.approx(0.1)
    assert ex.book_series(t, w, "none", 60).iloc[0] == pytest.approx(0.05)


def test_break_even_is_the_share_of_the_half_spread_that_leaves_nothing(ex):
    t = frame([1.0], [1.0]).assign(half_spread=0.5, hedge_cost_per_bp=0.01)
    w = np.array([1.0])
    # gross 1.0, hedge at 7 bps 0.07, spread 0.5: 1.0 - 0.07 - f * 0.5 = 0  ->  f = 1.86
    assert ex.break_even(t, w, 7.0) == pytest.approx((1.0 - 0.07) / 0.5)
