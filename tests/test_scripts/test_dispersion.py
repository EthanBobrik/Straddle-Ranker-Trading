"""Tests for scripts/dispersion.py: risk scales from expired trades only, risk-sized weights, the SPY short leg and both hedge ratios."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "dispersion.py"
T = pd.Timestamp


@pytest.fixture(scope="module")
def ds():
    spec = importlib.util.spec_from_file_location("dispersion", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_risk_scale_uses_only_trades_that_have_expired(ds):
    signals = pd.date_range("2010-01-15", periods=9, freq="28D")
    monthly = pd.DataFrame({"symbol": 1, "signal_date": signals, "expiry_date": signals + pd.Timedelta(days=35),
                            "net": [0.1, -0.1, 0.3, -0.3, 0.2, -0.2, 0.0, 5.0, 9.0]})
    scale = ds.risk_scale(monthly, lookback=12, least=6)
    # the 8th trade (index 7) sees the 6 trades whose expiry (signal + 35 days) is before its signal: indices 0..5
    assert scale[7] == pytest.approx(np.std([0.1, -0.1, 0.3, -0.3, 0.2, -0.2], ddof=1))
    assert np.isnan(scale[:7]).all()                                       # fewer than 6 expired trades (and no other name that day)


def test_risk_scale_falls_back_to_the_days_median(ds):
    days = [T("2010-01-15")] * 3
    monthly = pd.DataFrame({"symbol": [1, 2, 3], "signal_date": days, "expiry_date": [T("2010-02-19")] * 3, "net": [0.0, 0.0, 0.0]})
    assert np.isnan(ds.risk_scale(monthly)).all()                           # no history at all: no scale, so equal weights


def test_risk_weights_are_inverse_to_the_scale_and_sum_to_one(ds):
    f = pd.DataFrame({"signal_date": T("2010-01-15"), "s": [5.0, 4.0, 1.0, 0.0, -1.0], "risk": [0.1, 0.4, 0.2, 0.2, 0.2]})
    w = ds.long_weights(f, "s", "risk", share=0.4)                          # top 2 of 5: names 0 and 1
    assert w[2:].tolist() == [0.0, 0.0, 0.0]
    assert w[0] == pytest.approx(0.8) and w[1] == pytest.approx(0.2)
    eq = ds.long_weights(f, "s", "equal", share=0.4)
    assert eq[:2].tolist() == [0.5, 0.5]


def test_risk_weights_without_a_scale_are_equal(ds):
    f = pd.DataFrame({"signal_date": T("2010-01-15"), "s": [5.0, 4.0], "risk": [np.nan, np.nan]})
    assert ds.long_weights(f, "s", "risk", share=1.0).tolist() == [0.5, 0.5]


def test_the_short_spy_leg_pays_costs_like_the_long_one(ds):
    spy = pd.DataFrame({"signal_date": [T("2010-01-15")], "gross": [-1.0], "premium": [10.0], "half_spread": [0.2], "hedge_cost_per_bp": [0.01]})
    short = ds.spy_short(spy, "medium")                                     # (0.5 x half-spread, 7 bps)
    assert short.iloc[0] == pytest.approx((1.0 - 0.5 * 0.2 - 7 * 0.01) / 10.0)


def test_beta_hedge_uses_only_cohorts_that_have_expired(ds):
    idx = pd.date_range("2010-01-15", periods=30, freq="28D")
    rng = np.random.default_rng(0)
    spy = pd.Series(rng.normal(0, 0.1, 30), index=idx)
    book = 0.7 * spy + rng.normal(0, 0.01, 30)
    expiry = pd.Series(idx + pd.Timedelta(days=35), index=idx)
    h = ds.beta_hedge(book, spy, expiry, least=24)
    assert h.iloc[:25].isna().all()                                         # cohort 25 is the first with 24 expired before it
    assert h.iloc[-1] == pytest.approx(0.7, abs=0.05)
    book.iloc[-1] = 100.0                                                   # a cohort's own result never sets its ratio
    assert ds.beta_hedge(book, spy, expiry, least=24).iloc[-1] == pytest.approx(h.iloc[-1])


def test_vega_hedge_matches_vega_per_unit_of_premium(ds):
    book = pd.DataFrame({"signal_date": T("2010-01-15"), "vega": [20.0, 40.0], "premium": [10.0, 10.0]})
    spy = pd.DataFrame({"signal_date": [T("2010-01-15")], "vega": [60.0], "premium": [10.0]})
    h = ds.vega_hedge(book, np.array([0.5, 0.5]), spy)
    assert h.iloc[0] == pytest.approx((0.5 * 2 + 0.5 * 4) / 6)


def test_every_hedge_of_a_book_is_compared_on_the_same_cohorts(ds):
    rng = np.random.default_rng(1)
    days = pd.date_range("2008-01-18", periods=40, freq="28D")
    n = 5
    scored = pd.DataFrame({"signal_date": np.repeat(days, n), "expiry_date": np.repeat(days + pd.Timedelta(days=35), n),
                           "lgb": rng.normal(size=40 * n), "spread_pct": rng.uniform(0.01, 0.1, 40 * n),
                           "gross": rng.normal(0, 1, 40 * n), "premium": 10.0, "half_spread": 0.2, "hedge_cost_per_bp": 0.01,
                           "vega": 20.0, "risk": rng.uniform(0.1, 0.3, 40 * n)})
    spy = pd.DataFrame({"signal_date": days, "gross": rng.normal(0, 1, 40), "premium": 10.0, "half_spread": 0.02,
                        "hedge_cost_per_bp": 0.01, "vega": 50.0})
    found, _ = ds.books(scored, spy)
    for sizing in ("equal", "risk"):
        spans = {found[f"{sizing}/{h}/all"]["common_cohorts"][2] for h in ("none", "beta", "vega")}
        counts = {found[f"{sizing}/{h}/all"]["levels_2008_2025"]["medium"]["n"] for h in ("none", "beta", "vega")}
        assert len(spans) == 1 and counts == {40 - 25}                     # beta needs 24 expired cohorts: it starts at the 26th
        by_span = {found[f"{sizing}/{h}/all"]["medium_by_span"]["2008-2016"]["n"] for h in ("none", "beta", "vega")}
        worst = {tuple(found[f"{sizing}/{h}/all"]["worst_cohorts"]) for h in ("none", "beta", "vega")}
        assert len(by_span) == 1 and all(min(w) >= found[f"{sizing}/none/all"]["common_cohorts"][0] for w in worst)
        assert found[f"{sizing}/none/all"]["unhedged_all_cohorts"]["n"] == 40
        assert found[f"{sizing}/vega/all"]["minus_everything"]["n"] == 40 - 25
        assert list(found[f"{sizing}/vega/all"]["medium_by_period"]) == ["2008-2012"]          # the fixture ends in 2011


def test_the_everything_book_holds_every_eligible_name_equally(ds):
    f = pd.DataFrame({"signal_date": T("2010-01-15"), "s": [5.0, 4.0, np.nan, 0.0], "risk": [0.1, 0.4, 0.2, 0.2]})
    assert ds.long_weights(f, "s", "everything").tolist() == pytest.approx([1 / 3, 1 / 3, 0.0, 1 / 3])
