"""Tests for scripts/longvol_walkforward.py: one timeline from two pulls, the yearly folds, and the long, short and long-short books."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "longvol_walkforward.py"


@pytest.fixture(scope="module")
def wf():
    spec = importlib.util.spec_from_file_location("longvol_walkforward", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def month(folder: Path, sub: str, name: str, rows: pd.DataFrame):
    (folder / sub).mkdir(parents=True, exist_ok=True)
    rows.to_parquet(folder / sub / f"{name}.parquet", index=False)


def prices(secids, day):
    return pd.DataFrame({"secid": [float(s) for s in secids], "date": pd.Timestamp(day), "close": 10.0})


def test_one_timeline_takes_old_months_from_the_blind_pull_and_merges_the_months_both_have(wf, tmp_path):
    om = tmp_path / "om"
    month(om / "presample", "secprd", "2007-12", prices([1], "2007-12-31"))
    month(om / "presample", "secprd", "2008-01", prices([1], "2008-01-02"))          # a 2007 member, in the blind pull only
    month(om, "secprd", "2008-01", prices([1, 2], "2008-01-02"))                      # the main pull has it too, plus a 2008 member
    month(om, "secprd", "2008-02", prices([2], "2008-02-01"))
    (om / "universe.parquet").write_bytes(b"")
    joined = wf.joined_folder(om, tmp_path / "joined")
    files = sorted(p.stem for p in (joined / "secprd").glob("*.parquet"))
    assert files == ["2007-12", "2008-01", "2008-02"]
    both = pd.read_parquet(joined / "secprd" / "2008-01.parquet")
    assert sorted(both["secid"].astype(int)) == [1, 2]                                # merged, the shared row once
    assert (joined / "universe.parquet").exists()


def test_tree_count_comes_only_from_earlier_folds(wf):
    assert wf.choose(history=[], key="ic", default=300, best=max) == 300
    history = [{"ic": {100: 0.01, 300: 0.05}}, {"ic": {100: 0.04, 300: 0.03}}]
    assert wf.choose(history=history, key="ic", default=300, best=max) == 300            # mean 0.04 against 0.025


def trades_of(score, gross, day="2010-01-15"):
    n = len(score)
    return pd.DataFrame({"signal_date": pd.Timestamp(day), "score": score, "gross": gross, "premium": 10.0,
                         "half_spread": 0.0, "hedge_cost_per_bp": 0.0})


def test_short_book_sells_the_bottom_fifth(wf):
    t = trades_of(np.arange(10.0), np.full(10, -1.0))                                    # every straddle loses 10% of premium
    w = wf.weights(t, "score")
    assert w["short_bottom"].sum() == pytest.approx(-1.0) and np.flatnonzero(w["short_bottom"]).tolist() == [0, 1]
    assert w["long_top"].sum() == pytest.approx(1.0) and np.flatnonzero(w["long_top"]).tolist() == [8, 9]
    assert np.abs(w["long_short"]).sum() == pytest.approx(1.0)
    assert w["sell_all"].sum() == pytest.approx(-1.0)


def test_a_short_straddle_earns_what_the_long_one_loses_minus_costs(wf):
    t = trades_of(np.arange(5.0), np.full(5, -1.0)).assign(half_spread=0.2)
    w = wf.weights(t, "score")
    medium = wf.cohort_returns(t, w["sell_all"], "medium").iloc[0]
    assert medium == pytest.approx((1.0 - 0.5 * 0.2) / 10.0)                              # +10% less half of the half-spread
    none = wf.cohort_returns(t, w["buy_all"], "none").iloc[0]
    assert none == pytest.approx(-0.1)


def test_a_fold_trains_only_on_labels_that_end_before_its_year(wf):
    days = pd.bdate_range("1996-01-02", "1999-12-31")
    panel = pd.DataFrame({"date": days, "symbol": 1, "target_rv": 0.0})
    trades = pd.DataFrame({"signal_date": days, "expiry_date": days + pd.Timedelta(days=30)})
    vol_train, rank_train = wf.training_rows(panel, trades, 1998)
    assert vol_train["date"].max() < pd.Timestamp("1998-01-01") - pd.Timedelta(days=25)  # 21 trading days of target before the year
    assert rank_train["expiry_date"].max() < pd.Timestamp("1998-01-01")


def test_a_folds_score_for_later_choices_uses_only_labels_that_end_within_its_year(wf):
    days = pd.bdate_range("1997-01-02", "1999-12-31")
    panel = pd.DataFrame({"date": days, "symbol": 1, "target_rv": 0.0})
    trades = pd.DataFrame({"signal_date": days, "expiry_date": days + pd.Timedelta(days=30)})
    vol_rows, rank_rows = wf.selection_rows(panel, trades, 1998)
    assert vol_rows["date"].min() >= pd.Timestamp("1998-01-01") and vol_rows["date"].max() < pd.Timestamp("1998-12-05")
    assert rank_rows["signal_date"].min() >= pd.Timestamp("1998-01-01") and rank_rows["expiry_date"].max() < pd.Timestamp("1999-01-01")


def test_the_benchmark_holds_only_the_rows_the_score_can_rank(wf):
    t = trades_of(np.r_[np.arange(9.0), np.nan], np.full(10, -1.0))
    w = wf.weights(t, "score")
    assert w["buy_all"][9] == 0.0 and w["buy_all"].sum() == pytest.approx(1.0)
