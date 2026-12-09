"""
Per-name features from OptionMetrics tables, each built from data up to and including its own day.

    stock_features   from secprd: 252-day historical vol, idiosyncratic vol against SPY (63 and 252 days),
                     Amihud illiquidity, size, 1- and 12-month return, stock volume
    option_features  from stdopd, vsurfd, opvold: 91-day implied vol, term slope, skew, fly, option volume
    ranked           each day's cross-sectional percentile rank of some columns

Vols are logs in 21-day units, as trailing_rv_features and log_iv21 are, so log_hv252 - log_iv21 is the
historical-to-implied gap. Only option volume is used, not open interest: 1996-2007 has no open interest.
All outputs are keyed [date, symbol] with symbol = secid (int64).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from volregime.data import optionmetrics as om

MARKET_SECID = 109820          # SPY
H = 21.0                       # vols in 21-day units
STOCK_COLUMNS = ["log_hv252", "log_ivol63", "log_ivol252", "log_amihud21", "log_size", "ret_1m", "ret_12m", "log_stock_volume21"]
OPTION_COLUMNS = ["log_iv91", "term_slope", "skew", "fly", "log_option_volume21", "option_volume_surprise", "log_put_call21"]
_NS = "datetime64[ns]"


def _keyed(table: pd.DataFrame) -> pd.DataFrame:
    table = table[table["secid"].notna()]
    return table.assign(symbol=table["secid"].astype("int64"), date=pd.to_datetime(table["date"]).astype(_NS)).drop(columns="secid")


def _rolling(frame: pd.DataFrame, columns: list[str], window: int, how: str = "mean", min_periods: int | None = None) -> pd.DataFrame:
    """Per-symbol trailing window over `frame`'s rows (sorted by symbol, date), aligned to its index."""
    rolled = frame.groupby("symbol")[columns].rolling(window, min_periods=min_periods or window)
    return getattr(rolled, how)().reset_index(level=0, drop=True).reindex(frame.index)


def stock_features(secprd: pd.DataFrame, market: int = MARKET_SECID) -> pd.DataFrame:
    """[date, symbol] + STOCK_COLUMNS from secprd rows (secid, date, close, return, volume, shrout)."""
    rows = _keyed(secprd[secprd["return"].notna()]).sort_values(["symbol", "date"]).reset_index(drop=True)
    r = np.log1p(rows["return"].astype("float64"))
    m = rows["date"].map(pd.Series(r[rows["symbol"] == market].to_numpy(), index=rows.loc[rows["symbol"] == market, "date"]))
    close = rows["close"].abs().astype("float64").where(lambda c: c > 0)
    volume = rows["volume"].astype("float64")
    work = pd.DataFrame({"symbol": rows["symbol"], "r": r, "m": m, "rr": r * r, "mm": m * m, "rm": r * m,
                         "illiq": (r.abs() / (close * volume)).where(volume > 0), "volume": volume})
    out = rows[["date", "symbol"]].copy()
    out["log_hv252"] = np.log(np.sqrt(H * _rolling(work, ["rr"], 252, min_periods=200)["rr"]).clip(lower=1e-6))
    for window in (63, 252):
        mean = _rolling(work.dropna(subset=["m"]), ["r", "m", "rr", "mm", "rm"], window, min_periods=int(0.8 * window))
        var_r, var_m, cov = mean["rr"] - mean["r"] ** 2, mean["mm"] - mean["m"] ** 2, mean["rm"] - mean["r"] * mean["m"]
        resid = (var_r - cov ** 2 / var_m.where(var_m > 0)).clip(lower=1e-12)
        out[f"log_ivol{window}"] = 0.5 * np.log(H * resid)
    out["log_amihud21"] = np.log(_rolling(work, ["illiq"], 21, min_periods=15)["illiq"].clip(lower=1e-15))
    out["log_size"] = np.log(close * rows["shrout"].astype("float64").where(lambda s: s > 0))
    sums = _rolling(work, ["r"], 21, "sum")
    out["ret_1m"] = sums["r"]
    out["ret_12m"] = _rolling(work, ["r"], 252, "sum", min_periods=200)["r"] - sums["r"]      # 12 months, skipping the last one
    out["log_stock_volume21"] = np.log1p(_rolling(work, ["volume"], 21, "sum")["volume"])
    return out[["date", "symbol"] + STOCK_COLUMNS].reset_index(drop=True)


def option_features(stdopd: pd.DataFrame, vsurfd: pd.DataFrame, opvold: pd.DataFrame) -> pd.DataFrame:
    """[date, symbol] + log_iv21 + OPTION_COLUMNS from the standardized options, the 30-day surface and option volume."""
    iv30 = om.log_iv21(stdopd).assign(date=lambda t: t["date"].astype(_NS))
    long_end = stdopd[(stdopd["days"] == 91) & (stdopd["impl_volatility"] > 0)]
    iv91 = (_keyed(long_end).groupby(["date", "symbol"])["impl_volatility"].mean().rename("iv91").reset_index())
    out = iv30.merge(iv91, on=["date", "symbol"], how="outer")
    out["log_iv91"] = np.log(out["iv91"] * np.sqrt(H / 252.0))
    out["term_slope"] = out["log_iv91"] - out["log_iv21"]

    surface = _keyed(vsurfd[(vsurfd["days"] == 30) & (vsurfd["impl_volatility"] > 0)])
    grid = surface.pivot_table(index=["date", "symbol"], columns=surface["delta"].astype(int), values="impl_volatility", aggfunc="mean")
    grid = grid.reindex(columns=[-50, -25, 25, 50])
    atm = (grid[-50] + grid[50]) / 2.0
    shape = pd.DataFrame({"skew": (grid[-25] - grid[25]) / atm, "fly": (grid[-25] + grid[25]) / 2.0 / atm - 1.0}).reset_index()
    out = out.merge(shape, on=["date", "symbol"], how="outer")

    sides = _keyed(opvold[opvold["cp_flag"].isin(["C", "P"])])
    volume = sides.pivot_table(index=["symbol", "date"], columns="cp_flag", values="volume", aggfunc="sum").reindex(columns=["C", "P"]).fillna(0.0)
    volume = volume.reset_index().sort_values(["symbol", "date"]).reset_index(drop=True)
    volume["total"] = volume["C"] + volume["P"]
    last21 = _rolling(volume, ["C", "P", "total"], 21, "sum", min_periods=15)
    flow = volume[["date", "symbol"]].copy()
    flow["log_option_volume21"] = np.log1p(last21["total"])
    flow["option_volume_surprise"] = np.log1p(volume["total"]) - np.log1p(_rolling(volume, ["total"], 63, min_periods=40)["total"])
    flow["log_put_call21"] = np.log((last21["P"] + 1.0) / (last21["C"] + 1.0))
    out = out.merge(flow, on=["date", "symbol"], how="outer")
    return out[["date", "symbol", "log_iv21"] + OPTION_COLUMNS].sort_values(["date", "symbol"]).reset_index(drop=True)


def ranked(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """`frame` with `columns` replaced by each day's percentile rank (1 = highest); missing stays missing."""
    return frame.assign(**{c: frame.groupby("date")[c].rank(pct=True) for c in columns})
