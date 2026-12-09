"""
V8, step 10: an open exploration of the straddle ranker. Not registered: every year has been seen, so nothing here
is a confirmed result. Every variant is logged and counted, and only books with t >= 3 (or surviving Holm over the
whole family) are worth a second look.

    OM=<main checkout>/data/optionmetrics
    python scripts/explore_v8.py --om-dir $OM

For each straddle tenor (30 and 60 calendar days: monthly expiries are 4 or 5 weeks apart, so from the Monday after the
signal Friday they sit 25/32 or 53/60 days out and no 45-day straddle exists; the pulled rows stop at 67 days, so no 90),
the walk-forward of scripts/longvol_walkforward.py is rebuilt (same years, same purge, same tree choice from earlier
folds only) with four scores:
    lgb       the walk-forward's LightGBM ranker (all earlier years)
    window    the same ranker trained only on the last 4 years
    ensemble  the mean of each day's ranks of lgb and the ridge ranker
    raw       LightGBM trained on the net return itself (not minus the day's mean), so it predicts whether a straddle
              makes money: the threshold book buys every name it predicts above 0 and is flat when there is none
Books (weekly hedge, every cost level; each day's weights add up to 1 in absolute value):
    top10 / top20 / top33   buy the top tenth, fifth or third       short20  sell the bottom fifth
    ls50                    half top20, half short20                ls75     three quarters top20, one quarter short20
    buy_all                 every straddle the score can rank (the benchmark)
on all names or only the tighter half of each day by the traded straddle's quoted spread on the signal day.
Returns are per unit of premium, scaled to one month (x 30 / tenor). Break-even: the share of the quoted half-spread
at which a book earns nothing, with the hedge at 7 bps and at 1 bp.
"""

import argparse
import contextlib
import datetime
import json
import shutil
import sys
import tempfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import breadth_trade as bt
import longvol as lv
import longvol_walkforward as wf
from cost_study import tight
from volregime.portfolio.variance_premium import positions, rank_ic
from volregime.utils import ledger

T = pd.Timestamp
TENORS = [30, 60]
SIGNALS = ["lgb", "window", "ensemble"]
MODELS = ["lgb", "window", "raw"]
SHARES = {"top10": 0.1, "top20": 0.2, "top33": 1 / 3}
FILTERS = {"all": None, "tight_half": 0.5}
WINDOW_YEARS, BAR_T = 4, 3.0
LABEL = "exploratory, not registered: every year has been seen; judge by t >= 3 or Holm over the whole family"
RESULT = ROOT / "runs" / "v8" / "explore.json"
COHORTS = ROOT / "runs" / "v8" / "explore_cohorts.parquet"


@contextlib.contextmanager
def tenor(days: int):
    """The straddle picker (breadth_trade.month_straddles) looks for `days`-day straddles inside the block."""
    old, bt.TARGET_DAYS = bt.TARGET_DAYS, days
    try:
        yield
    finally:
        bt.TARGET_DAYS = old


def tradable(days: pd.DatetimeIndex, tenor_days: int) -> pd.DatetimeIndex:
    """Signal days whose straddle (entry up to 4 days later, expiry up to tenor + 7) can expire within the data."""
    return days[days + pd.Timedelta(days=tenor_days + 11) <= wf.LAST]


def window(rows: pd.DataFrame, start, years: int) -> pd.DataFrame:
    return rows[rows["signal_date"] >= T(start) - pd.DateOffset(years=years)]


def hac_h(tenor_days: int) -> int:
    """diebold_mariano's h for monthly cohorts that stay open about tenor / 21 trading days: 2 lags at 30 days, one more per 15."""
    return 3 + (tenor_days - 30) // 15


def ensemble(frame: pd.DataFrame, a: str, b: str) -> np.ndarray:
    rank = lambda c: frame.groupby("signal_date")[c].rank(pct=True)
    return ((rank(a) + rank(b)) / 2).to_numpy()


def book_weights(frame: pd.DataFrame, score: str) -> dict[str, np.ndarray]:
    dates, s = frame["signal_date"].to_numpy(), frame[score].to_numpy(dtype="float64")
    top = {name: positions(dates, s, "long_top", share) for name, share in SHARES.items()}
    short = -positions(dates, -s, "long_top", lv.SHARE)
    return {**top, "short20": short, "ls50": 0.5 * top["top20"] + 0.5 * short, "ls75": 0.75 * top["top20"] + 0.25 * short,
            "buy_all": positions(dates, np.where(np.isnan(s), np.nan, 0.0), "long_all")}


def threshold_weights(frame: pd.DataFrame, score: str) -> np.ndarray:
    s = frame[score].to_numpy(dtype="float64")
    return positions(frame["signal_date"].to_numpy(), np.where(s > 0, s, np.nan), "long_all")


def book_series(frame: pd.DataFrame, w: np.ndarray, level: str, tenor_days: int, flat_months: bool = False) -> pd.Series:
    """Each cohort's P&L per unit of premium, scaled to one month; with `flat_months` a cohort with no position counts as 0."""
    s = wf.cohort_returns(frame, w, level) * 30 / tenor_days
    return s.reindex(pd.DatetimeIndex(np.unique(frame["signal_date"])), fill_value=0.0) if flat_months else s


def break_even(frame: pd.DataFrame, w: np.ndarray, bps: float) -> float:
    """Share f of the quoted half-spread at which the book's mean cohort P&L is 0: (gross - bps x hedge) / spread."""
    dates, premium = frame["signal_date"].to_numpy(), frame["premium"].to_numpy()
    per = lambda x: pd.Series(x / premium).groupby(dates).sum()
    held = (pd.Series(np.abs(w)).groupby(dates).sum() > 0).to_numpy()
    gross, spread = per(w * frame["gross"].to_numpy())[held], per(np.abs(w) * frame["half_spread"].to_numpy())[held]
    hedge = per(np.abs(w) * frame["hedge_cost_per_bp"].to_numpy())[held]
    return float((gross.mean() - bps * hedge.mean()) / spread.mean())


# ── the walk-forward with four scores ──

def fit_lgb(rows: pd.DataFrame, target: str):
    rows = rows.dropna(subset=[target])
    return lgb.LGBMRegressor(**lv.LGB).fit(rows[lv.RANKED], rows[target])


def folds(panel: pd.DataFrame, trades: pd.DataFrame, monthly: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
    history, scored = [], []
    for year in wf.YEARS:
        start, stop = T(f"{year}-01-01"), min(T(f"{year}-12-31"), wf.LAST)
        trees = {m: wf.choose(history, f"ic_{m}", wf.DEFAULT_TREES, max) for m in MODELS}
        _, train = wf.training_rows(panel, trades, year)
        ranker = lv.fit_ranker(train)
        models = {"lgb": ranker["lgb"], "window": fit_lgb(window(train, start, WINDOW_YEARS), "label"), "raw": fit_lgb(train, "net")}
        _, chosen = wf.selection_rows(panel, trades, year)                 # labels ending within the year: later folds choose from these
        dates, net = chosen["signal_date"].to_numpy(), chosen["net"].to_numpy()
        fold = {"year": year, "trees": trees, "train_rows": int(ranker["rows"])}
        for m, model in models.items():
            fold[f"ic_{m}"] = {k: float(rank_ic(dates, model.predict(chosen[lv.RANKED], num_iteration=k), net).mean()) for k in lv.TREES}
        month = monthly[(monthly["signal_date"] >= start) & (monthly["signal_date"] <= stop)].copy()
        for m, model in models.items():
            month[m] = model.predict(month[lv.RANKED], num_iteration=trees[m])
        month["ridge"] = ranker["ridge"].predict(month[lv.RANKED].fillna(0.5))
        month["ensemble"] = ensemble(month, "lgb", "ridge")
        scored.append(month.assign(fold=year))
        history.append(fold)
        print(f"  {year}: rank IC lgb {fold['ic_lgb'][trees['lgb']]:+.4f}, window {fold['ic_window'][trees['window']]:+.4f}, "
              f"raw {fold['ic_raw'][trees['raw']]:+.4f}; {len(month):,} monthly trades", flush=True)
    return history, pd.concat(scored, ignore_index=True)


def analyse(scored: pd.DataFrame, tenor_days: int) -> tuple[dict, dict]:
    """Every book of every score and filter: stats at each cost level, against buy_all, by span, and the break-even spread."""
    h, found, series = hac_h(tenor_days), {}, {}
    dates = scored["signal_date"].to_numpy()
    for f_name, share in FILTERS.items():
        for sig in SIGNALS + ["raw"]:
            frame = scored.assign(eligible=tight(scored, sig, share))
            if sig == "raw":
                books = {"threshold": (threshold_weights(frame, "eligible"), True)}
            else:
                books = {name: (w, False) for name, w in book_weights(frame, "eligible").items()}
            benchmark = book_series(frame, book_weights(frame, "eligible")["buy_all"], lv.LEVEL, tenor_days)
            for book, (w, flat) in books.items():
                name = f"{tenor_days}d/{sig}/{f_name}/{book}"
                levels = {level: book_series(frame, w, level, tenor_days, flat) for level in lv.COSTS}
                s = levels[lv.LEVEL]
                found[name] = {"levels": {level: lv.stats(v, h) for level, v in levels.items()},
                               "break_even": {"7bps": break_even(frame, w, 7.0), "1bp": break_even(frame, w, 1.0)},
                               "by_span": {span: lv.stats(wf.in_years(s, *years), h) for span, years in wf.SPANS.items()},
                               "invested_months": float((pd.Series(np.abs(w)).groupby(dates).sum() > 0).mean())}
                if w.min() >= 0 and book != "buy_all":
                    found[name]["minus_buy_all"] = lv.stats((s - benchmark).dropna(), h)
                if book != "buy_all":
                    series[name] = s
    return found, series


def family(series: dict, tenors_h: dict) -> dict:
    """One-sided test of every book (mean > 0 at medium costs), Holm over all of them, and the t >= 3 bar."""
    tests = {name: lv.one_sided(s, tenors_h[int(name.split("d/")[0])]) for name, s in series.items()}
    adjusted = lv.holm_adjust({k: v["p"] for k, v in tests.items()})
    for name, v in tests.items():
        v["p_holm"] = adjusted[name]
        v["clears"] = bool(v["t"] >= BAR_T or adjusted[name] < 0.05)
    return {"count": len(tests), "cleared": sorted(k for k, v in tests.items() if v["clears"]), "tests": tests}


def main():
    parser = argparse.ArgumentParser(description="V8 step 10: exploration of tenors, scores, books and costs")
    parser.add_argument("--om-dir", required=True, help="The folder fetch_optionmetrics.py writes")
    args = parser.parse_args()
    code = {**lv.recorded_code(), str(Path(__file__).resolve().relative_to(ROOT)): lv.sha256(__file__)}
    result = {"what": f"Exploration of tenors, scores, books and costs on the walk-forward ({LABEL}).",
              "started_at": datetime.datetime.now().isoformat(timespec="seconds"), "label": LABEL, "tenors": {}, "code": code}
    all_series = {}
    work = Path(tempfile.mkdtemp(prefix="om_joined_"))
    try:
        joined = wf.joined_folder(Path(args.om_dir), work)
        for days in TENORS:
            print(f"Tenor {days} days", flush=True)
            with tenor(days):
                data = lv.load(joined, "all")
            panel = data["panel"]
            trades = lv.with_features(lv.trades_for(panel, data), panel)
            monthly = trades[trades["signal_date"].isin(tradable(lv.monthly_signal_days(data["calendar"]), days))]
            history, scored = folds(panel, trades, monthly)
            found, series = analyse(scored, days)
            if days == 30:
                saved = pd.read_parquet(wf.COHORTS).set_index("signal_date")["lgb_ranker/long_top"]
                mine = series["30d/lgb/all/top20"]
                assert len(mine) == len(saved) and np.allclose(mine.reindex(saved.index), saved), "the 30-day rebuild must be the walk-forward"
            result["tenors"][str(days)] = {"rows": {"daily_trades": int(len(trades)), "monthly_trades": int(len(scored)),
                                                    "cohorts": int(scored["signal_date"].nunique())},
                                           "folds": history, "books": found}
            all_series.update(series)
            RESULT.write_text(json.dumps(result, indent=2, default=float) + "\n")          # both kept if a later tenor fails
            pd.DataFrame(all_series).rename_axis("signal_date").reset_index().to_parquet(COHORTS, index=False)
            del data, panel, trades, monthly, scored
    finally:
        shutil.rmtree(work)

    result["family"] = family(all_series, {d: hac_h(d) for d in TENORS})
    result["finished_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    RESULT.write_text(json.dumps(result, indent=2, default=float) + "\n")
    pd.DataFrame(all_series).rename_axis("signal_date").reset_index().to_parquet(COHORTS, index=False)
    fam = result["family"]
    ledger.record(lv.LEDGER, {"name": "explore v8", "hypothesis": "exploration", "what": f"{fam['count']} books over {len(TENORS)} tenors ({LABEL}).",
                              "numbers": {"count": fam["count"], "cleared": fam["cleared"]}})
    best = sorted(fam["tests"].items(), key=lambda kv: -kv[1]["t"])[:15]
    print(json.dumps({k: {"mean": round(v["mean"], 4), "t": round(v["t"], 2), "p_holm": round(v["p_holm"], 3)} for k, v in best}, indent=2))
    print(f"{fam['count']} books; cleared the bar: {fam['cleared']}")
    print(f"Saved {RESULT}")


if __name__ == "__main__":
    main()
