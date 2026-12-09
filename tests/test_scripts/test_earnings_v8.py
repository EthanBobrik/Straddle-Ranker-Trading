"""Tests for scripts/earnings_v8.py: tying I/B/E/S announcements to secids, projected dates, and the per-trade earnings features."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "earnings_v8.py"
T = pd.Timestamp


@pytest.fixture(scope="module")
def ev():
    spec = importlib.util.spec_from_file_location("earnings_v8", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_an_announcement_belongs_to_the_secid_that_carried_its_cusip_at_the_time(ev):
    secnmd = pd.DataFrame({"secid": [1.0, 1.0, 2.0], "effect_date": pd.to_datetime(["1996-01-01", "2005-06-01", "2006-01-01"]),
                           "cusip": ["AAA11111", "BBB22222", "AAA11111"]})            # secid 2 takes over AAA's CUSIP in 2006
    ibes = pd.DataFrame({"cusip": ["AAA11111", "AAA11111", "AAA11111", "BBB22222", "AAA11111"],
                         "anndats": pd.to_datetime(["1995-04-20", "2004-04-20", "2007-04-20", "2008-04-20", "2004-04-20"]),
                         "anntims": ["08:00:00", "16:30:00", None, "09:00:00", "16:30:00"]})
    out = ev.link(secnmd, ibes)
    got = sorted(zip(out["secid"], out["announced"]))
    assert got == [(1, T("1995-04-20 08:00")), (1, T("2004-04-20 16:30")), (1, T("2008-04-20 09:00")), (2, T("2007-04-20"))]


def test_projected_announcements_are_a_year_later_on_the_same_weekday_and_hour(ev):
    announced = pd.Series(pd.to_datetime(["2010-04-20 16:30"]))
    projected = ev.project(announced)
    assert projected.tolist() == [T("2011-04-19 16:30")] and projected.iloc[0].dayofweek == announced.iloc[0].dayofweek


def test_features_flag_a_reaction_inside_the_straddles_life_and_count_days_to_the_next(ev):
    rows = pd.DataFrame({"symbol": [1, 1, 2], "signal_date": [T("2010-01-15"), T("2010-03-19"), T("2010-01-15")],
                         "entry_date": [T("2010-01-19"), T("2010-03-22"), T("2010-01-19")],
                         "expiry_date": [T("2010-02-19"), T("2010-04-16"), T("2010-02-19")]})
    reactions = {1: pd.DatetimeIndex([T("2009-12-31"), T("2010-01-19"), T("2010-02-10"), T("2010-05-05")])}
    f = ev.features(rows, reactions, prefix="x")
    # row 0: 2010-01-19 is the entry day itself (its move is in the entry price), 2010-02-10 is inside the life
    assert f["x_life"].tolist()[:2] == [1.0, 0.0]
    assert f["x_days"].tolist()[:2] == [4.0, 47.0]                                     # to 2010-01-19, and to 2010-05-05
    assert f["x_recent"].tolist()[:2] == [1.0, 0.0]                                    # 2009-12-31 is within 30 days of 2010-01-15
    assert np.isnan(f.iloc[2]).all()                                                   # no announcements known for the name


def test_days_to_the_next_reaction_is_missing_beyond_the_horizon(ev):
    rows = pd.DataFrame({"symbol": [1], "signal_date": [T("2010-01-15")], "entry_date": [T("2010-01-19")], "expiry_date": [T("2010-02-19")]})
    f = ev.features(rows, {1: pd.DatetimeIndex([T("2010-09-01")])}, prefix="x")
    assert np.isnan(f["x_days"].iloc[0]) and f["x_life"].iloc[0] == 0.0


def test_a_reused_cusip_goes_back_no_further_than_the_previous_holder(ev):
    secnmd = pd.DataFrame({"secid": [1.0, 1.0, 2.0], "effect_date": pd.to_datetime(["2000-01-01", "2005-06-01", "2006-01-01"]),
                           "cusip": ["AAA11111", "BBB22222", "AAA11111"]})
    ibes = pd.DataFrame({"cusip": ["AAA11111"], "anndats": pd.to_datetime(["2005-03-01"]), "anntims": ["08:00:00"]})
    assert ev.link(secnmd, ibes)["secid"].tolist() == [1]             # secid 1 held AAA11111 then; secid 2 had not appeared


def test_features_are_missing_until_the_name_is_covered_on_the_signal_day(ev):
    rows = pd.DataFrame({"symbol": [1, 1, 1, 1], "signal_date": pd.to_datetime(["1998-01-16", "2012-05-18", "2013-05-17", "2016-01-15"]),
                         "entry_date": pd.to_datetime(["1998-01-20", "2012-05-21", "2013-05-20", "2016-01-19"]),
                         "expiry_date": pd.to_datetime(["1998-02-20", "2012-06-15", "2013-06-21", "2016-02-19"])})
    actual = {1: pd.DatetimeIndex(pd.to_datetime(["2012-04-20", "2012-07-20", "2012-10-19", "2013-01-18", "2013-04-19"]))}
    covered, projectable = ev.coverage(rows, actual)
    # 1998: not covered yet. 2012-05: covered, but no announcement a year back to project from. 2013-05: both. 2016: lapsed.
    assert covered.tolist() == [False, True, True, False]
    assert projectable.tolist() == [False, False, True, False]


def test_with_earnings_blanks_rows_before_coverage_and_ranks_the_rest(ev):
    calendar = pd.bdate_range("2011-01-03", "2014-12-31")
    announced = pd.DataFrame({"secid": 1, "announced": pd.to_datetime(["2012-04-20 08:00", "2012-07-20 08:00", "2012-10-19 08:00",
                                                                      "2013-01-18 08:00", "2013-04-19 08:00", "2013-07-19 08:00"])})
    trades = pd.DataFrame({"symbol": [1, 1, 2], "signal_date": pd.to_datetime(["2012-01-13", "2013-07-12", "2013-07-12"]),
                           "entry_date": pd.to_datetime(["2012-01-17", "2013-07-15", "2013-07-15"]),
                           "expiry_date": pd.to_datetime(["2012-02-17", "2013-08-16", "2013-08-16"])})
    out = ev.with_earnings(trades, announced, calendar)
    assert out.loc[0, ["act_life", "act_days", "act_recent", "proj_life", "proj_days"]].isna().all()   # before coverage
    assert out.loc[1, "act_life"] == 1.0 and out.loc[1, "proj_life"] == 1.0                            # 2013-07-19 / 2013-07-19 projected from 2012-07-20
    assert out.loc[2, ["act_life", "proj_life"]].isna().all() and "rank_proj_life" in out
