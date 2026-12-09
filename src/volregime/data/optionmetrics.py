"""
OptionMetrics (IvyDB US) files, as scripts/fetch_optionmetrics.py writes them, in the project's own tables.

    read_months   one table's monthly parquet files, concatenated (half-written files are skipped)
    chain         option rows (opprcd) as the raw chain table every option source hands over
    returns       daily log total returns (secprd), keyed by secid
    log_iv21      OptionMetrics' own 30-day at-the-money implied vol (stdopd) in the project's units

Securities are keyed by OptionMetrics' secid, which never changes, not by ticker, which is
reused (META, SPY) and renamed (QQQ was QQQQ). OptionMetrics leaves a missing implied vol or
Greek empty; it stays NaN here, and the quality filters drop it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CHAIN_COLUMNS = ["date", "act_symbol", "expiration", "strike", "call_put", "bid", "ask", "vol", "delta", "gamma", "theta", "vega", "rho"]


def month_files(folder, first=None, end=None) -> list[Path]:
    """The <YYYY-MM>.parquet files in `folder` of the months from `first` to `end`, oldest first."""
    files = sorted(f for f in Path(folder).glob("*.parquet") if not f.name.startswith("._"))   # ._: macOS metadata on exFAT drives
    low = "" if first is None else f"{pd.Timestamp(first):%Y-%m}"
    high = "9999" if end is None else f"{pd.Timestamp(end):%Y-%m}"
    return [f for f in files if low <= f.stem <= high]


def read_months(folder, columns: list[str] | None = None, end=None, first=None, filters=None) -> pd.DataFrame:
    """The monthly files of `folder` concatenated, `date` as datetime, rows outside `first`..`end` dropped; `filters` go to read_parquet."""
    files = month_files(folder, first, end)
    if not files:
        raise FileNotFoundError(f"No monthly files in {folder}")
    table = pd.concat([pd.read_parquet(f, columns=columns, filters=filters) for f in files], ignore_index=True)
    table["date"] = pd.to_datetime(table["date"])
    keep = pd.Series(True, index=table.index)
    if first is not None:
        keep &= table["date"] >= pd.Timestamp(first)
    if end is not None:
        keep &= table["date"] <= pd.Timestamp(end)
    return table[keep].reset_index(drop=True)


def chain(opprcd: pd.DataFrame) -> pd.DataFrame:
    """
    Option rows in the raw chain table (CHAIN_COLUMNS).

    Only standard contracts are kept (ss_flag '0' or empty): adjusted contracts after a split
    or merger deliver something other than 100 shares, so their prices and deltas do not
    match the stock. Monthly options before 2015 carry the Saturday after their last trading
    day as exdate; that day becomes the Friday before, as runs/v8/preregistration_presample.json
    registers. The development source keeps the Saturday, so before 2015 the two differ by
    one day to expiry.
    """
    rows = opprcd[opprcd["ss_flag"].isna() | opprcd["ss_flag"].astype(str).str.strip().isin(["0", ""])]
    expiry = pd.to_datetime(rows["exdate"])
    expiry = expiry - pd.to_timedelta((expiry.dt.dayofweek == 5).astype(int), unit="D")
    return pd.DataFrame({
        "date": pd.to_datetime(rows["date"]), "act_symbol": rows["secid"].astype("int64").astype(str), "expiration": expiry,
        "strike": rows["strike_price"] / 1000.0, "call_put": rows["cp_flag"], "bid": rows["best_bid"], "ask": rows["best_offer"],
        "vol": rows["impl_volatility"], "delta": rows["delta"], "gamma": rows["gamma"], "theta": rows["theta"],
        "vega": rows["vega"], "rho": np.nan,
    }).astype({c: "float64" for c in ("strike", "bid", "ask", "vol", "delta", "gamma", "theta", "vega", "rho")}).reset_index(drop=True)


def returns(secprd: pd.DataFrame) -> pd.DataFrame:
    """[date, symbol (secid, int64), log_return]: log(1 + return), OptionMetrics' total return with distributions."""
    rows = secprd[secprd["return"].notna()]
    return pd.DataFrame({"date": pd.to_datetime(rows["date"]), "symbol": rows["secid"].astype("int64"),
                         "log_return": np.log1p(rows["return"].astype("float64"))}).reset_index(drop=True)


def log_iv21(stdopd: pd.DataFrame) -> pd.DataFrame:
    """
    [date, symbol, log_iv21] from the 30-day standardized options: the mean of the call's and the
    put's implied vol (or the one that exists), scaled as surface_factors.delta_surface_factors
    scales its at-the-money vol: log(iv * sqrt(21 / 252)).
    """
    rows = stdopd[(stdopd["days"] == 30) & (stdopd["impl_volatility"] > 0)]
    iv = rows["impl_volatility"].astype("float64").groupby([rows["secid"].astype("int64").rename("symbol"),
                                                           pd.to_datetime(rows["date"]).rename("date")]).mean()
    out = np.log(iv * np.sqrt(21.0 / 252.0)).rename("log_iv21").reset_index()
    return out[["date", "symbol", "log_iv21"]]
