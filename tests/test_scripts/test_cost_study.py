"""Tests for scripts/cost_study.py: band hedging, re-pricing the walk-forward's trades, the tight-spread filter and the run-once guard."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volregime.portfolio.variance_premium import build_trades

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "cost_study.py"


@pytest.fixture(scope="module")
def cs():
    spec = importlib.util.spec_from_file_location("cost_study", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_band_rebalances_only_when_the_hedge_drifts_past_it(cs):
    delta = np.array([0.0, 0.05, 0.15, 0.2, 0.3])                          # the last close is expiry: nothing held after it
    assert cs.banded(delta, 0.1).tolist() == [0.0, 0.0, 0.15, 0.15]


def test_band_zero_is_the_daily_hedge_and_a_huge_band_never_rebalances(cs):
    delta = np.array([0.1, -0.3, 0.4, 0.2, 0.9])
    assert cs.banded(delta, 0.0).tolist() == delta[:-1].tolist()
    assert cs.banded(delta, 10.0).tolist() == [0.1] * 4


def _one_trade():
    days = pd.bdate_range("2021-03-01", periods=30)
    rng = np.random.default_rng(0)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 30))), index=days)
    straddles = pd.DataFrame({"date": [days[1]], "symbol": ["AAA"], "expiration": [days[22]], "strike": [close.iloc[1]],
                              "spot": [close.iloc[1]], "bid": [6.0], "ask": [6.4]})
    signals = pd.DataFrame({"date": [days[0]], "symbol": ["AAA"]})
    return signals, straddles, {"AAA": close}


@pytest.mark.parametrize("every", [1, 5, 21])
def test_repricing_with_a_fixed_frequency_matches_build_trades(cs, every):
    signals, straddles, closes = _one_trade()
    trades = build_trades(signals, straddles, closes, hedge_cost_bps=1.0, hedge_every=every)[0]
    again = cs.reprice(trades, closes, {"every": every})
    assert again["gross"].iloc[0] == pytest.approx(trades["gross"].iloc[0])
    assert again["hedge_cost_per_bp"].iloc[0] == pytest.approx(trades["hedge_cost"].iloc[0])


def test_a_wider_band_trades_less_stock(cs):
    signals, straddles, closes = _one_trade()
    trades = build_trades(signals, straddles, closes, hedge_cost_bps=1.0)[0]
    tight, wide = (cs.reprice(trades, closes, {"band": b})["hedge_cost_per_bp"].iloc[0] for b in (0.0, 0.2))
    assert wide < tight
    assert tight == pytest.approx(trades["hedge_cost"].iloc[0])          # a zero band is the daily hedge


def test_tight_filter_keeps_the_tightest_share_of_each_day_and_drops_unknown_spreads(cs):
    frame = pd.DataFrame({"signal_date": pd.to_datetime(["2010-01-15"] * 5 + ["2010-02-19"] * 2),
                          "score": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
                          "spread_pct": [0.01, 0.05, 0.02, np.nan, 0.04, 0.3, 0.1]})
    kept = cs.tight(frame, "score", 0.5)
    assert np.isnan(kept[[1, 3, 4, 5]]).all() and kept[[0, 2, 6]].tolist() == [1.0, 3.0, 7.0]
    assert cs.tight(frame, "score", None).tolist() == frame["score"].tolist()


def test_run_refuses_changed_code_and_a_second_run(cs, tmp_path, monkeypatch):
    monkeypatch.setattr(cs, "REGISTRATION", tmp_path / "registration.json")
    monkeypatch.setattr(cs, "LEDGER", tmp_path / "ledger.json")
    om = tmp_path / "om"
    om.mkdir()
    with pytest.raises(SystemExit):
        cs.check_registered(om)                                            # nothing registered yet
    cs.register()
    cs.check_registered(om)
    saved = json.loads(cs.REGISTRATION.read_text())
    saved["code"][next(iter(saved["code"]))] = "0" * 64
    cs.REGISTRATION.write_text(json.dumps(saved))
    with pytest.raises(SystemExit, match="changed"):
        cs.check_registered(om)
    cs.register(force=True)
    cs.mark_started(om)
    with pytest.raises(SystemExit, match="already"):
        cs.check_registered(om)
    with pytest.raises(SystemExit, match="already"):
        cs.register(force=True)


def test_the_marker_beside_the_data_blocks_a_run_from_another_checkout(cs, tmp_path, monkeypatch):
    monkeypatch.setattr(cs, "REGISTRATION", tmp_path / "registration.json")
    monkeypatch.setattr(cs, "LEDGER", tmp_path / "ledger.json")       # this checkout's ledger has no run
    om = tmp_path / "om"
    om.mkdir()
    (om / cs.MARKER).write_text("")
    cs.register()
    with pytest.raises(SystemExit, match="already"):
        cs.check_registered(om)


def test_the_hashes_cover_the_data_code_the_walk_forward_records(cs):
    hashed = cs.code_hashes()
    assert "scripts/cost_study.py" in hashed and "scripts/breadth_trade.py" in hashed and "src/volregime/data/om_features.py" in hashed
