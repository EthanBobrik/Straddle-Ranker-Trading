"""Tests for scripts/breadth_trade.py: split-proof closes, straddles from OptionMetrics rows, and the trade study's wiring."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "breadth_trade.py"


@pytest.fixture(scope="module")
def bt():
    spec = importlib.util.spec_from_file_location("breadth_trade", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_closes_run_through_a_split_and_a_quote_midpoint(bt):
    secprd = pd.DataFrame({"secid": [7.0, 7.0, 7.0], "date": pd.to_datetime(["2014-06-05", "2014-06-06", "2014-06-09"]),
                           "close": [600.0, -606.0, 101.0], "cfadj": [1.0, 1.0, 6.0], "return": [0.0, 0.01, 0.0]})
    close = bt.adjusted_closes(secprd)[7]
    assert close.tolist() == [600.0, 606.0, 606.0]          # negative close = bid/ask midpoint; cfadj undoes the 6:1 split


def test_a_spin_off_day_has_no_close_so_no_straddle_is_held_across_it(bt):
    # eBay, 2015-07-20: the PayPal spin-off. The close falls 57%, cfadj stays, the total return is +5.6%.
    secprd = pd.DataFrame({"secid": [9.0, 9.0, 9.0], "date": pd.to_datetime(["2015-07-16", "2015-07-17", "2015-07-20"]),
                           "close": [66.0, 66.29, 28.57], "cfadj": [24.0, 24.0, 24.0], "return": [0.0, 0.0044, 0.0564]})
    close = bt.adjusted_closes(secprd)[9]
    assert close.iloc[:2].notna().all() and np.isnan(close.iloc[2])


def option_rows(date, exdate, strike, cp, bid, ask, ss="0", secid=5.0):
    return {"secid": secid, "date": pd.Timestamp(date), "exdate": pd.Timestamp(exdate), "cp_flag": cp, "strike_price": strike * 1000,
            "best_bid": bid, "best_offer": ask, "impl_volatility": 0.3, "delta": 0.5, "gamma": 0.01, "theta": -0.1, "vega": 0.2,
            "ss_flag": ss}


def test_one_at_the_money_straddle_of_standard_contracts_near_30_days(bt):
    rows = pd.DataFrame([
        option_rows("2015-06-01", "2015-07-01", 100, "C", 3.0, 3.2), option_rows("2015-06-01", "2015-07-01", 100, "P", 2.0, 2.2),
        option_rows("2015-06-01", "2015-07-01", 110, "C", 0.5, 0.6), option_rows("2015-06-01", "2015-07-01", 110, "P", 9.0, 9.4),
        option_rows("2015-06-01", "2015-08-01", 100, "C", 5.0, 5.2), option_rows("2015-06-01", "2015-08-01", 100, "P", 4.0, 4.2),
        option_rows("2015-06-01", "2015-07-01", 101, "C", 1.0, 1.1, ss="1"), option_rows("2015-06-01", "2015-07-01", 101, "P", 1.0, 1.1, ss="1"),
    ])
    spot = pd.DataFrame({"date": [pd.Timestamp("2015-06-01")], "symbol": [5], "spot": [100.8]})
    out = bt.month_straddles(rows, spot)
    assert len(out) == 1
    row = out.iloc[0]
    assert (row["symbol"], row["strike"], row["expiration"]) == (5, 100.0, pd.Timestamp("2015-07-01"))
    assert (row["bid"], row["ask"]) == pytest.approx((5.0, 5.4))


def test_a_saturday_expiry_38_days_out_is_a_friday_37_days_out(bt):
    rows = pd.DataFrame([option_rows("2014-05-14", "2014-06-21", 100, "C", 3.0, 3.2), option_rows("2014-05-14", "2014-06-21", 100, "P", 2.0, 2.2)])
    spot = pd.DataFrame({"date": [pd.Timestamp("2014-05-14")], "symbol": [5], "spot": [100.0]})
    out = bt.month_straddles(rows, spot)
    assert out["expiration"].tolist() == [pd.Timestamp("2014-06-20")]


def synthetic(n_names=8, n_days=160, seed=0):
    """Names with different, steady vols; implied vol the same for all, so the realised vol alone ranks the straddles."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2015-01-02", periods=n_days)
    closes, preds, quotes = {}, [], []
    for k in range(n_names):
        vol = 0.15 + 0.05 * k
        path = 100 * np.exp(np.cumsum(rng.normal(0, vol / np.sqrt(252), n_days)))
        closes[k] = pd.Series(path, index=days)
        for t in range(n_days - 30):
            log_iv = np.log(0.30 * np.sqrt(21 / 252))
            target = np.log(vol * np.sqrt(21 / 252)) + rng.normal(0, 0.05)
            preds.append({"date": days[t], "symbol": k, "log_iv21": log_iv, "log_rv21": target, "target_rv": target,
                          "har+static": log_iv + rng.normal(0, 0.05), "har_iv+static": 0.5 * (log_iv + target), "fold": -1 - t // 63})
            entry = days[t + 1]
            premium = 2 * 0.4 * path[t + 1] * 0.30 * np.sqrt(28 / 365)
            quotes.append({"date": entry, "symbol": k, "expiration": days[t + 21], "strike": path[t + 1], "spot": path[t + 1],
                           "bid": premium * 0.97, "ask": premium * 1.03})
    straddles = pd.DataFrame(quotes).drop_duplicates(["date", "symbol"])
    return pd.DataFrame(preds), straddles, closes


def test_trade_study_scores_the_primary_book_and_the_oracle_ranks_best(bt):
    preds, straddles, closes = synthetic()
    report, trades = bt.trade_study(preds, straddles, closes, current={0, 1})
    book, rule, level = bt.PRIMARY
    assert set(report["books"][f"{book}/{rule}"][level]) >= {"mean_pct", "t_stat", "p_value"}
    assert report["primary"]["book"] == f"{book}/{rule}"
    ic = {name: r["mean_rank_ic"] for name, r in report["rank_ic"].items()}
    assert ic["oracle"] >= ic["har_iv+static"] > 0.3 > ic["har+static"]       # the noisy price-only forecast ranks nothing
    assert set(report["unseen_names"]) >= {"rank_ic", level}
    assert {"gap_" + name for name in bt.FORECASTS} <= set(trades.columns)
    assert report["break_even"]["blend"][level] is None or report["break_even"]["blend"][level] >= -1.0


def test_unseen_names_leave_the_current_ones_out(bt):
    preds, straddles, closes = synthetic(n_names=6)
    report, _ = bt.trade_study(preds, straddles, closes, current={0, 1})
    assert report["unseen_names"]["names"] == 4
