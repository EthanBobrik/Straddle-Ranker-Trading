"""OptionMetrics rows in the project's tables (src/volregime/data/optionmetrics.py)."""

import numpy as np
import pandas as pd
import pytest

from volregime.data.optionmetrics import chain, log_iv21, read_months, returns


def opprcd(**overrides):
    row = {"secid": 101594.0, "date": pd.Timestamp("2004-11-15").date(), "exdate": pd.Timestamp("2004-12-18").date(),
           "cp_flag": "C", "strike_price": 32500.0, "best_bid": 1.1, "best_offer": 1.2, "impl_volatility": 0.31,
           "delta": 0.52, "gamma": 0.08, "vega": 4.1, "theta": -3.2, "ss_flag": "0", "volume": 10.0, "open_interest": 50.0}
    row.update(overrides)
    return pd.DataFrame([row])


def test_chain_units_and_columns():
    out = chain(opprcd())
    assert list(out.columns) == ["date", "act_symbol", "expiration", "strike", "call_put", "bid", "ask", "vol",
                                 "delta", "gamma", "theta", "vega", "rho"]
    row = out.iloc[0]
    assert row["strike"] == 32.5 and row["call_put"] == "C" and row["act_symbol"] == "101594"
    assert (row["bid"], row["ask"], row["vol"], row["delta"]) == (1.1, 1.2, 0.31, 0.52)
    assert np.isnan(row["rho"])


def test_saturday_expiry_moves_to_the_friday_before():
    saturday = chain(opprcd(exdate=pd.Timestamp("2004-12-18").date()))       # 2004-12-18 is a Saturday
    friday = chain(opprcd(exdate=pd.Timestamp("2017-12-15").date()))         # already a Friday
    assert saturday["expiration"].iloc[0] == pd.Timestamp("2004-12-17")
    assert friday["expiration"].iloc[0] == pd.Timestamp("2017-12-15")


def test_only_standard_contracts_are_kept():
    rows = pd.concat([opprcd(ss_flag="0"), opprcd(ss_flag=None), opprcd(ss_flag=""), opprcd(ss_flag="1"), opprcd(ss_flag="E")])
    assert len(chain(rows)) == 3


def test_missing_greeks_stay_missing_and_fail_the_quality_filters():
    from volregime.data.cleaning import filter_quality, rename_iv_column
    out = rename_iv_column(chain(opprcd(impl_volatility=None, delta=None)))
    assert out["iv"].isna().all() and out["delta"].isna().all()
    filters = {"min_bid": 0.05, "max_spread_pct": 0.5, "min_iv": 0.02, "max_iv": 5.0, "min_delta_abs": 0.02, "max_delta_abs": 0.98}
    assert filter_quality(out, filters).empty


def test_returns_are_log_total_returns_keyed_by_secid():
    secprd = pd.DataFrame({"secid": [101594.0, 101594.0, 101594.0], "date": pd.to_datetime(["2005-01-03", "2005-01-04", "2005-01-05"]),
                           "return": [np.nan, 0.01, -0.02], "close": [-30.0, 30.3, 29.7]})
    out = returns(secprd)
    assert out["symbol"].dtype == np.int64 and out["symbol"].iloc[0] == 101594
    assert out["log_return"].tolist() == pytest.approx([np.log(1.01), np.log(0.98)])
    assert list(out.columns) == ["date", "symbol", "log_return"]


def test_log_iv21_averages_call_and_put_and_scales_to_21_days():
    stdopd = pd.DataFrame({
        "secid": [1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 3.0],
        "date": pd.to_datetime(["2005-01-03"] * 7),
        "days": [30.0, 30.0, 10.0, 60.0, 30.0, 30.0, 30.0],
        "cp_flag": ["C", "P", "C", "C", "P", "C", "P"],
        "impl_volatility": [0.20, 0.30, 0.9, 0.9, 0.25, np.nan, np.nan],
    })
    out = log_iv21(stdopd).set_index("symbol")["log_iv21"]
    scale = np.sqrt(21 / 252)
    assert out[1] == pytest.approx(np.log(0.25 * scale))     # mean of call and put at 30 days only
    assert out[2] == pytest.approx(np.log(0.25 * scale))     # the one side that exists
    assert 3 not in out.index                                # neither side: no row


def test_rows_of_later_days_do_not_change_earlier_ones():
    early = pd.concat([opprcd(), opprcd(date=pd.Timestamp("2004-11-16").date())])
    late = pd.concat([early, opprcd(date=pd.Timestamp("2004-11-17").date(), strike_price=99000.0)])
    assert chain(late).iloc[:2].reset_index(drop=True).equals(chain(early).reset_index(drop=True))


def test_read_months_stops_at_end_and_reads_every_month(tmp_path):
    for month, day in (("2010-01", "2010-01-29"), ("2010-02", "2010-02-26")):
        pd.DataFrame({"secid": [1.0], "date": [pd.Timestamp(day).date()]}).to_parquet(tmp_path / f"{month}.parquet")
    (tmp_path / "2010-03.parquet.tmp").write_text("half written")
    (tmp_path / "._2010-01.parquet").write_bytes(b"\x00\x05\x16\x07 macOS AppleDouble")   # what exFAT drives get beside each file
    assert len(read_months(tmp_path)) == 2
    assert read_months(tmp_path, end="2010-01-31")["date"].max() == pd.Timestamp("2010-01-29")


def test_read_months_opens_only_the_months_asked_for_and_passes_filters(tmp_path):
    for month, day in (("2007-12", "2007-12-31"), ("2008-01", "2008-01-02"), ("2008-02", "2008-02-01")):
        pd.DataFrame({"secid": [1.0, 2.0], "days": [30, 60], "date": [pd.Timestamp(day).date()] * 2}).to_parquet(tmp_path / f"{month}.parquet")
    (tmp_path / "2007-11.parquet").write_text("not parquet: opening it would fail")
    out = read_months(tmp_path, first="2007-12-15", end="2008-01-31", filters=[("days", "=", 30)])
    assert list(out["date"]) == [pd.Timestamp("2007-12-31"), pd.Timestamp("2008-01-02")] and set(out["days"]) == {30}


def test_an_empty_month_pulled_with_no_types_does_not_break_the_30_day_vol(tmp_path):
    pd.DataFrame({"secid": [1.0], "date": [pd.Timestamp("2001-01-02").date()], "days": [30], "impl_volatility": [0.3],
                  "cp_flag": ["C"]}).to_parquet(tmp_path / "2001-01.parquet")
    pd.DataFrame({c: pd.Series([], dtype="object") for c in ("secid", "date", "days", "impl_volatility", "cp_flag")}).to_parquet(
        tmp_path / "2001-02.parquet")
    out = log_iv21(read_months(tmp_path, filters=[("days", "=", 30)]))
    assert len(out) == 1 and out["log_iv21"].dtype == "float64"
