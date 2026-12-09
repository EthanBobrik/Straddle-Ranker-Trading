"""
V8, step 11: the ranker's long book with the market's volatility hedged by a short SPY straddle, and sized by risk.
Exploratory, like step 10 (scripts/explore_v8.py): every year has been seen; judge by t >= 3.

    OM=<main checkout>/data/optionmetrics
    python scripts/dispersion.py --om-dir $OM

Most of a straddle book's monthly swing is shared: when the market's volatility jumps or collapses every straddle
moves with it. A short 30-day SPY straddle, bought and hedged like the others (weekly, the same cost levels; SPY's
quoted spread is about a tenth of a single stock's), takes that out:
    beta   short h SPY straddles per unit of the book's premium, h the slope of the book's gross return on the SPY
           straddle's over the cohorts that had expired by the signal day (at least 24; none before)
    vega   h = the book's vega per unit of premium / the SPY straddle's: equal exposure to one vol point
Sizing inside the book (the top fifth of the walk-forward's LightGBM ranker):
    equal  each straddle the same premium (the walk-forward's)
    everything  every straddle the ranker can score, equal premium: the control (a plain dispersion book, no ranking)
    risk   premium in proportion to 1 / the sd of the name's last 12 expired monthly straddle returns (at least 6;
           floored at a quarter of the day's median; names with no scale get the day's median)
SPY options are on disk from 2005; every hedged book is scored on 2008-2025 (the hedge ratios have history by then).
Returns are per unit of the long book's premium; the short leg adds h units of SPY premium.
"""

import argparse
import datetime
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import explore_v8 as ex
import longvol as lv
import longvol_walkforward as wf
from cost_study import tight
from volregime.data.om_features import MARKET_SECID
from volregime.portfolio.variance_premium import build_trades, positions
from volregime.utils import ledger

SIZINGS, HEDGES = ["equal", "risk", "everything"], ["none", "beta", "vega"]
SHARE, LOOKBACK, LEAST, LEAST_COHORTS = lv.SHARE, 12, 6, 24
HEDGED_SPAN = (2008, 2025)
PERIODS = {"2008-2012": (2008, 2012), "2013-2017": (2013, 2017), "2018-2025": (2018, 2025)}
LABEL = ex.LABEL
RESULT = ROOT / "runs" / "v8" / "dispersion.json"
COHORTS = ROOT / "runs" / "v8" / "dispersion_cohorts.parquet"


def risk_scale(monthly: pd.DataFrame, lookback: int = LOOKBACK, least: int = LEAST) -> np.ndarray:
    """Each row's sd of its name's last `lookback` monthly net returns that expired before the signal day (NaN with fewer than `least`)."""
    out = np.full(len(monthly), np.nan)
    position = pd.Series(np.arange(len(monthly)), index=monthly.index)
    for _, g in monthly.groupby("symbol"):
        g = g.sort_values("signal_date")
        signal, expiry, net = g["signal_date"].to_numpy(), g["expiry_date"].to_numpy(), g["net"].to_numpy()
        for i, row in enumerate(position[g.index].to_numpy()):
            past = net[expiry < signal[i]][-lookback:]
            if len(past) >= least:
                out[row] = past.std(ddof=1)
    return out


def long_weights(frame: pd.DataFrame, score: str, sizing: str, share: float = SHARE) -> np.ndarray:
    """The top `share` of the score each day; equal premium, or premium in proportion to 1 / the row's `risk` scale."""
    dates = frame["signal_date"].to_numpy()
    held = positions(dates, frame[score].to_numpy(dtype="float64"), "long_top", 1.0 if sizing == "everything" else share) > 0
    if sizing in ("equal", "everything"):
        size = held.astype("float64")
    else:
        risk = frame["risk"].astype("float64")
        median = risk.groupby(dates).transform("median")
        risk = risk.fillna(median).clip(lower=0.25 * median)
        size = np.where(held, 1.0 / risk.to_numpy(), 0.0)
        size = np.where(held & ~np.isfinite(size), 1.0, size)             # a day with no scale at all: equal premium
        size = np.where(held & np.isnan(median.to_numpy()), 1.0, size)
    total = pd.Series(size).groupby(dates).transform("sum").to_numpy()
    return np.where(total > 0, size / np.where(total > 0, total, 1.0), 0.0)


def spy_short(spy: pd.DataFrame, level: str) -> pd.Series:
    """Selling one SPY straddle, per unit of its premium: minus its gross P&L, minus its share of the spread and the hedge cost."""
    fraction, bps = lv.COSTS[level]
    cost = fraction * spy["half_spread"] + bps * spy["hedge_cost_per_bp"]
    return pd.Series(((-spy["gross"] - cost) / spy["premium"]).to_numpy(), index=pd.DatetimeIndex(spy["signal_date"]))


def beta_hedge(book: pd.Series, spy: pd.Series, expiry: pd.Series, least: int = LEAST_COHORTS) -> pd.Series:
    """Slope of the book's gross return on the SPY straddle's over the cohorts that had expired before each signal day."""
    both = pd.concat([book, spy], axis=1, keys=["book", "spy"]).dropna()
    ends = expiry.reindex(both.index)
    h = pd.Series(np.nan, index=both.index)
    for day in both.index:
        past = both[(ends < day).to_numpy()]
        if len(past) >= least:
            h[day] = np.cov(past["book"], past["spy"])[0, 1] / past["spy"].var()
    return h


def vega_hedge(frame: pd.DataFrame, w: np.ndarray, spy: pd.DataFrame) -> pd.Series:
    """The book's vega per unit of premium over the SPY straddle's, per cohort."""
    dates = frame["signal_date"].to_numpy()
    book = pd.Series(w * frame["vega"].to_numpy() / frame["premium"].to_numpy()).groupby(dates).sum()
    book.index = pd.DatetimeIndex(book.index)
    own = pd.Series((spy["vega"] / spy["premium"]).to_numpy(), index=pd.DatetimeIndex(spy["signal_date"]))
    return book / own.reindex(book.index)


def spy_trades(days: pd.DatetimeIndex, data: dict) -> pd.DataFrame:
    signals = pd.DataFrame({"date": days, "symbol": MARKET_SECID})
    trades, _ = build_trades(signals, data["quotes"], data["closes"], hedge_cost_bps=1.0, hedge_every=lv.HEDGE_EVERY)
    return trades.rename(columns={"hedge_cost": "hedge_cost_per_bp"})


def books(scored: pd.DataFrame, spy: pd.DataFrame) -> tuple[dict, dict]:
    """Every sizing x hedge x filter book at every cost level, its stats on 1998-2025 and 2008-2025, and its worst cohorts."""
    found, series, commons = {}, {}, {}
    expiry = scored.groupby("signal_date")["expiry_date"].max()
    expiry.index = pd.DatetimeIndex(expiry.index)
    hedged_years = lambda s: wf.in_years(s, *HEDGED_SPAN)
    for f_name, share in ex.FILTERS.items():
        frame = scored.assign(eligible=tight(scored, "lgb", share))
        for sizing in SIZINGS:
            w = long_weights(frame, "eligible", sizing)
            long = {level: wf.cohort_returns(frame, w, level) for level in lv.COSTS}
            ratios = {"beta": beta_hedge(long["none"], -spy_short(spy, "none"), expiry), "vega": vega_hedge(frame, w, spy)}
            by_hedge = {"none": long}
            for hedge in ("beta", "vega"):
                by_hedge[hedge] = {level: (long[level] + ratios[hedge] * spy_short(spy, level).reindex(long[level].index)).dropna()
                                   for level in lv.COSTS}
            # every hedge of this book is compared on the same cohorts: those where both hedge ratios exist
            common = hedged_years(by_hedge["beta"][lv.LEVEL]).index.intersection(by_hedge["vega"][lv.LEVEL].index)
            for hedge in HEDGES:
                name = f"{sizing}/{hedge}/{f_name}"
                levels = by_hedge[hedge]
                s = levels[lv.LEVEL]
                found[name] = {"levels_2008_2025": {level: lv.stats(v.reindex(common)) for level, v in levels.items()},
                               "common_cohorts": [str(common.min().date()), str(common.max().date()), int(len(common))],
                               "medium_by_span": {span: lv.stats(wf.in_years(s.reindex(common), *years)) for span, years in wf.SPANS.items()
                                                  if len(wf.in_years(s.reindex(common), *years)) > lv.MONTHLY_H},
                               "worst_cohorts": {str(d.date()): float(v) for d, v in s.reindex(common).nsmallest(5).items()}}
                found[name]["medium_by_period"] = {p: lv.stats(wf.in_years(s.reindex(common), *years)) for p, years in PERIODS.items()
                                                   if len(wf.in_years(s.reindex(common), *years)) > lv.MONTHLY_H}
                commons[name] = common
                if hedge == "none":                                           # the unhedged book over every cohort it has (from 1998)
                    found[name]["unhedged_all_cohorts"] = lv.stats(s)
                if hedge != "none":
                    h = ratios[hedge].dropna()
                    found[name]["hedge_ratio"] = {"mean": float(h.mean()), "min": float(h.min()), "max": float(h.max()), "cohorts": int(len(h))}
                series[name] = s
        for sizing in ("equal", "risk"):                                  # the ranking's own part: minus the unranked book, same hedge
            for hedge in HEDGES:
                name = f"{sizing}/{hedge}/{f_name}"
                gap = (series[name] - series[f"everything/{hedge}/{f_name}"]).reindex(commons[name]).dropna()
                found[name]["minus_everything"] = lv.stats(gap)
    return found, series


def main():
    parser = argparse.ArgumentParser(description="V8 step 11: the long book hedged with SPY straddles and sized by risk")
    parser.add_argument("--om-dir", required=True, help="The folder fetch_optionmetrics.py writes")
    args = parser.parse_args()
    code = {**lv.recorded_code(), str(Path(__file__).resolve().relative_to(ROOT)): lv.sha256(__file__)}
    work = Path(tempfile.mkdtemp(prefix="om_joined_"))
    try:
        data = lv.load(wf.joined_folder(Path(args.om_dir), work), "all")
    finally:
        shutil.rmtree(work)
    panel = data["panel"]
    trades = lv.with_features(lv.trades_for(panel, data), panel)
    monthly = trades[trades["signal_date"].isin(ex.tradable(lv.monthly_signal_days(data["calendar"]), 30))]
    monthly = monthly.assign(risk=risk_scale(monthly))
    _, scored = ex.folds(panel, trades, monthly)
    saved = pd.read_parquet(wf.COHORTS).set_index("signal_date")["lgb_ranker/long_top"]
    again = wf.cohort_returns(scored, long_weights(scored, "lgb", "equal"), lv.LEVEL)
    assert len(again) == len(saved) and np.allclose(again.reindex(saved.index), saved), "the rebuild must be the walk-forward"

    days = pd.DatetimeIndex(np.unique(scored["signal_date"]))
    spy = spy_trades(days, data)
    covered = days[days.year >= HEDGED_SPAN[0]]
    print(f"SPY straddles on {spy['signal_date'].isin(covered).sum()} of {len(covered)} signal days from 2008", flush=True)
    found, series = books(scored, spy)
    spy_alone = {level: lv.stats(wf.in_years(spy_short(spy, level), *HEDGED_SPAN)) for level in lv.COSTS}
    result = {"what": f"The long book hedged with a short SPY straddle and sized by risk ({LABEL}).",
              "run_at": datetime.datetime.now().isoformat(timespec="seconds"),
              "rows": {"monthly_trades": int(len(scored)), "cohorts": int(len(days)), "spy_cohorts": int(spy["signal_date"].isin(covered).sum()),
                       "spy_median_spread": float((spy["half_spread"] / spy["premium"]).median())},
              "books": found, "spy_short_alone_2008_2025": spy_alone, "code": code}
    RESULT.write_text(json.dumps(result, indent=2, default=float) + "\n")
    pd.DataFrame(series).rename_axis("signal_date").reset_index().to_parquet(COHORTS, index=False)
    ledger.record(lv.LEDGER, {"name": "dispersion v8", "hypothesis": "exploration", "what": f"{len(found)} hedged and risk-sized books ({LABEL}).",
                              "numbers": {k: {m: v["levels_2008_2025"]["medium"][m] for m in ("mean", "t")} for k, v in found.items()}})
    for name, v in found.items():
        m = v["levels_2008_2025"]["medium"]
        print(f"{name:24s} 2008-2025 medium {100 * m['mean']:+.2f}% (t {m['t']:.2f}, sd {100 * m['sd']:.1f}%, worst {100 * m['worst']:+.0f}%)")
    print(f"Saved {RESULT}")


if __name__ == "__main__":
    main()
