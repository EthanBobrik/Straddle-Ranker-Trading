"""Tests for data/om_features.py: per-name features from OptionMetrics tables, built from the past only."""

import numpy as np
import pandas as pd
import pytest

from volregime.data import om_features as f

DAYS = pd.bdate_range("2010-01-04", periods=400)
SPY = f.MARKET_SECID


def secprd(seed=0, n=400, beta=2.0, noise=0.01):
    rng = np.random.default_rng(seed)
    m = rng.normal(0, 0.01, n)
    stock = beta * m + rng.normal(0, noise, n)
    rows = []
    for secid, r in ((SPY, m), (7, stock)):
        close = 50 * np.exp(np.cumsum(r))
        rows.append(pd.DataFrame({"secid": float(secid), "date": DAYS[:n], "close": close, "return": np.expm1(r),
                                  "cfadj": 1.0, "volume": 1e6 + 1e5 * rng.random(n), "shrout": 1000.0}))
    return pd.concat(rows, ignore_index=True)


def test_idiosyncratic_vol_is_the_residual_of_the_market_beta():
    out = f.stock_features(secprd(noise=0.01)).query("symbol == 7").dropna(subset=["log_ivol63"])
    assert np.exp(out["log_ivol63"]).median() == pytest.approx(0.01 * np.sqrt(21), rel=0.15)
    assert out["log_hv252"].notna().any()


def test_stock_features_use_only_the_past():
    full = f.stock_features(secprd())
    cut = DAYS[300]
    short = f.stock_features(secprd().query("date <= @cut"))
    a = full[full["date"] <= cut].set_index(["date", "symbol"]).sort_index()
    b = short.set_index(["date", "symbol"]).sort_index()
    pd.testing.assert_frame_equal(a, b)


def option_tables(n=120, seed=1):
    rng = np.random.default_rng(seed)
    days = DAYS[:n]
    std = pd.concat([pd.DataFrame({"secid": 7.0, "date": days, "days": d, "impl_volatility": iv + 0.01 * rng.random(n), "cp_flag": cp})
                     for d, iv in ((30, 0.30), (91, 0.33)) for cp in ("C", "P")], ignore_index=True)
    vs = pd.concat([pd.DataFrame({"secid": 7.0, "date": days, "days": 30.0, "delta": float(dl), "impl_volatility": iv, "cp_flag": cp})
                    for dl, iv, cp in ((-50, 0.30, "P"), (-25, 0.34, "P"), (25, 0.28, "C"), (50, 0.30, "C"))], ignore_index=True)
    ov = pd.concat([pd.DataFrame({"secid": 7.0, "date": days, "cp_flag": cp, "volume": v * (1 + rng.random(n))})
                    for cp, v in (("C", 1000.0), ("P", 500.0))]
                   + [pd.DataFrame({"secid": 7.0, "date": days, "cp_flag": pd.NA, "volume": 9e9})], ignore_index=True)
    return std, vs, ov


def test_term_slope_skew_and_fly_follow_the_surface_factor_formulas():
    std, vs, ov = option_tables()
    out = f.option_features(std, vs, ov).iloc[-1]
    assert out["skew"] == pytest.approx((0.34 - 0.28) / 0.30)
    assert out["fly"] == pytest.approx((0.34 + 0.28) / 2 / 0.30 - 1)
    assert out["term_slope"] == pytest.approx(np.log(0.33 / 0.30), abs=0.05)


def test_option_volume_uses_the_call_and_put_rows_not_the_total_row():
    std, vs, ov = option_tables()
    out = f.option_features(std, vs, ov).dropna(subset=["log_put_call21"])
    assert out["log_put_call21"].iloc[-1] == pytest.approx(np.log(0.5), abs=0.1)
    assert out["log_option_volume21"].iloc[-1] < np.log(21 * 3000.0)        # the 9e9 total rows are ignored


def test_option_features_use_only_the_past():
    std, vs, ov = option_tables()
    cut = DAYS[90]
    full = f.option_features(std, vs, ov)
    short = f.option_features(*(t[t["date"] <= cut] for t in (std, vs, ov)))
    a = full[full["date"] <= cut].set_index(["date", "symbol"]).sort_index()
    pd.testing.assert_frame_equal(a, short.set_index(["date", "symbol"]).sort_index())


def test_ranks_are_within_each_day():
    frame = pd.DataFrame({"date": ["a", "a", "a", "b", "b"], "x": [3.0, 1.0, 2.0, 10.0, np.nan]})
    out = f.ranked(frame, ["x"])
    assert out["x"].tolist()[:3] == [1.0, pytest.approx(1 / 3), pytest.approx(2 / 3)]
    assert out["x"].iloc[3] == 1.0 and np.isnan(out["x"].iloc[4])
