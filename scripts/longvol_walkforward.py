"""
V8, step 8: the long-only study's design run as one sequential walk-forward, 1998 to 2025-04, with short books added.

    OM=<main checkout>/data/optionmetrics
    python scripts/longvol_walkforward.py --om-dir $OM

Every OptionMetrics year in order: the 1996-2007 pull and the 2008-2025 pull are read as one timeline (the two
months both hold, 2008-01 and 2008-02, are merged). Each year Y from 1998 on, the straddle ranker and the vol
model are refitted on every label that ended before Y (scripts/longvol.py's models, features and costs) and
Y's monthly cohorts are traded with them. Nothing is chosen with later data: a fold's tree counts are the ones
with the best mean out-of-sample result over the earlier folds, scored only on labels that ended within each fold's year (300 for the first fold), and the "sequential"
score is the LightGBM ranker unless 252-day historical minus implied vol had the higher mean rank IC so far.

Books (medium costs; each day's weights add up to 1 in absolute value; P&L per unit of premium):
    long_top      buy the top fifth of the score        buy_all    buy every straddle
    short_bottom  sell the bottom fifth of the score    sell_all   sell every straddle
    long_short    half of each of the first two

Every year here has been seen: the 1996-2007 and 2017-2025 results of the registered design are in
runs/v8/longvol_confirm.json and longvol_test.json. This shows how the design would have run live; it is not a
new test. The registered models in runs/v8_models/ are not touched.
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

import longvol as lv
from volregime.data import optionmetrics as om
from volregime.evaluation.stat_tests import per_sample_qlike
from volregime.portfolio.variance_premium import positions, rank_ic

T = pd.Timestamp
FIRST, LAST = T("1996-01-02"), T("2025-04-22")
lv.PERIODS["all"], lv.READ_END["all"] = (FIRST, LAST), LAST
YEARS = list(range(1998, LAST.year + 1))
DEFAULT_TREES = 300
SCORES = ["lgb_ranker", "sequential", "ridge_ranker", "gap252", "vol_gap"]
BOOKS = ["long_top", "buy_all", "short_bottom", "sell_all", "long_short"]
SPANS = {"1998-2025": (1998, 2025), "1998-2007": (1998, 2007), "2008-2016": (2008, 2016), "2017-2025": (2017, 2025)}
RESULT = ROOT / "runs" / "v8" / "longvol_walkforward.json"
COHORTS = ROOT / "runs" / "v8" / "longvol_walkforward_cohorts.parquet"
LABEL = "sequential walk-forward over seen years: how the design would have run live, not a new test"
_KEYS = {"secprd": ["secid", "date"], "stdopd": ["secid", "date", "days", "cp_flag"]}


def joined_folder(om_dir: Path, out: Path) -> Path:
    """A folder that reads like one pull: months before 2008 from presample/, the rest from the main pull, shared months merged."""
    om_dir, out = Path(om_dir).resolve(), Path(out)
    for sub in ("secprd", "stdopd", "vsurfd", "chain_near", "chain_full"):
        old = {f.stem: f for f in om.month_files(om_dir / "presample" / sub)}
        new = {f.stem: f for f in om.month_files(om_dir / sub)}
        (out / sub).mkdir(parents=True, exist_ok=True)
        for stem in sorted(set(old) | set(new)):
            target = out / sub / f"{stem}.parquet"
            if stem in old and stem in new:
                rows = pd.concat([pd.read_parquet(old[stem]), pd.read_parquet(new[stem])], ignore_index=True)
                rows.drop_duplicates(subset=_KEYS.get(sub)).to_parquet(target, index=False)
            else:
                target.symlink_to(old.get(stem) or new[stem])
    for name in ("universe.parquet", "meta", "opvold"):
        if (om_dir / name).exists():
            (out / name).symlink_to(om_dir / name)
    return out


def choose(history: list[dict], key: str, default: int, best=max) -> int:
    """The tree count with the best mean result over the earlier folds; `default` for the first fold."""
    if not history:
        return default
    counts = list(history[0][key])
    return best(counts, key=lambda k: np.mean([fold[key][k] for fold in history]))


def training_rows(panel: pd.DataFrame, trades: pd.DataFrame, year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rows a fold may learn from: vol rows whose 21-day target ends before the year, trades of days whose every label does."""
    start = T(f"{year}-01-01")
    calendar = np.unique(panel["date"].to_numpy())
    last_train = calendar[max(int(np.searchsorted(calendar, np.datetime64(start))) - 22, 0)]
    return panel[panel["date"] <= last_train], lv.training_days(trades, start)


def selection_rows(panel: pd.DataFrame, trades: pd.DataFrame, year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The year's rows whose labels end before the next year: what a fold reports for the next folds' choices."""
    vol, rank = training_rows(panel, trades, year + 1)
    start = T(f"{year}-01-01")
    return vol[vol["date"] >= start], rank[rank["signal_date"] >= start]


def weights(trades: pd.DataFrame, score: str) -> dict[str, np.ndarray]:
    dates = trades["signal_date"].to_numpy()
    s = trades[score].to_numpy(dtype="float64")
    long = positions(dates, s, "long_top", lv.SHARE)
    short = -positions(dates, -s, "long_top", lv.SHARE)
    everything = positions(dates, np.where(np.isnan(s), np.nan, 0.0), "long_all")       # the rows the score can rank
    return {"long_top": long, "buy_all": everything, "short_bottom": short, "sell_all": -everything, "long_short": 0.5 * long + 0.5 * short}


def cohort_returns(trades: pd.DataFrame, w: np.ndarray, level: str) -> pd.Series:
    """Each cohort's P&L per unit of premium: long or short, every position pays its share of the spread and the hedge."""
    fraction, bps = lv.COSTS[level]
    cost = fraction * trades["half_spread"].to_numpy() + bps * trades["hedge_cost_per_bp"].to_numpy()
    pnl = (w * trades["gross"].to_numpy() - np.abs(w) * cost) / trades["premium"].to_numpy()
    dates = trades["signal_date"].to_numpy()
    held = pd.Series(np.abs(w)).groupby(dates).sum() > 0
    out = pd.Series(pnl).groupby(dates).sum()
    return out[held.reindex(out.index).to_numpy()]


def in_years(series: pd.Series, first: int, last: int) -> pd.Series:
    return series[(series.index.year >= first) & (series.index.year <= last)]


def folds(panel: pd.DataFrame, trades: pd.DataFrame, monthly: pd.DataFrame) -> tuple[list[dict], pd.DataFrame, pd.Series]:
    history, scored, vol_gain = [], [], []
    for year in YEARS:
        start, stop = T(f"{year}-01-01"), min(T(f"{year}-12-31"), LAST)
        rank_trees, vol_trees = choose(history, "rank_ic", DEFAULT_TREES, max), choose(history, "qlike", DEFAULT_TREES, min)
        use_gap = bool(history) and np.mean([f["rank_ic"][rank_trees] for f in history]) < np.mean([f["rank_ic_gap252"] for f in history])
        vol_train, rank_train = training_rows(panel, trades, year)
        vol, ranker = lv.fit_vol(vol_train), lv.fit_ranker(rank_train)
        rows = panel[(panel["date"] >= start) & (panel["date"] <= stop)].dropna(subset=lv.REFERENCE + lv.MARKET + ["target_rv"])
        chosen_vol, test = selection_rows(panel, trades, year)          # labels ending within the year: later folds choose from these
        chosen_vol = chosen_vol.dropna(subset=lv.REFERENCE + lv.MARKET + ["target_rv"])
        dates, net = test["signal_date"].to_numpy(), test["net"].to_numpy()
        fold = {"year": year, "rank_trees": rank_trees, "vol_trees": vol_trees, "sequential_score": "gap252" if use_gap else "lgb_ranker",
                "train_rows": {"vol": vol["rows"], "ranker": ranker["rows"]}, "rank_ic": {}, "qlike": {},
                "rank_ic_gap252": float(rank_ic(dates, test["gap252"].to_numpy(), net).mean())}
        for k in lv.TREES:
            fold["rank_ic"][k] = float(rank_ic(dates, ranker["lgb"].predict(test[lv.RANKED], num_iteration=k), net).mean())
            candidate, _ = lv.predict_vol(vol, chosen_vol, k)
            fold["qlike"][k] = float(per_sample_qlike(candidate, chosen_vol["target_rv"]).mean())
        candidate, reference = lv.predict_vol(vol, rows, vol_trees)
        fold["qlike_har_iv"] = float(per_sample_qlike(reference, rows["target_rv"]).mean())
        vol_gain.append(pd.Series(per_sample_qlike(reference, rows["target_rv"]) - per_sample_qlike(candidate, rows["target_rv"]))
                        .groupby(rows["date"].to_numpy()).mean())
        month = monthly[(monthly["signal_date"] >= start) & (monthly["signal_date"] <= stop)]
        month = lv.with_scores(month, lv.scores(month, ranker, vol, rank_trees, vol_trees))
        scored.append(month.assign(sequential=month[fold["sequential_score"]], fold=year))
        history.append(fold)
        print(f"{year}: rank IC {fold['rank_ic'][rank_trees]:+.4f} (gap252 {fold['rank_ic_gap252']:+.4f}), "
              f"QLIKE {fold['qlike'][vol_trees]:.4f} vs {fold['qlike_har_iv']:.4f}, {len(month):,} monthly trades", flush=True)
    return history, pd.concat(scored), pd.concat(vol_gain)


def summary(scored: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    series = {(score, book, level): cohort_returns(scored, w, level)
              for score in SCORES for book, w in weights(scored, score).items() for level in lv.COSTS}
    medium = lambda score, book: series[(score, book, lv.LEVEL)]
    out = {"books": {}, "by_year": {}, "costs": {}}
    for score in SCORES:
        out["books"][score], out["by_year"][score] = {}, {}
        for book in BOOKS:
            s = medium(score, book)
            out["books"][score][book] = {span: lv.stats(in_years(s, *years)) for span, years in SPANS.items()}
            out["by_year"][score][book] = {str(y): float(v) for y, v in s.groupby(s.index.year).mean().items()}
        for book, benchmark in (("long_top", "buy_all"), ("short_bottom", "sell_all")):
            gap = (medium(score, book) - medium(score, benchmark)).dropna()
            out["books"][score][f"{book}_minus_{benchmark}"] = {span: lv.stats(in_years(gap, *years)) for span, years in SPANS.items()}
        out["costs"][score] = {book: {level: lv.stats(series[(score, book, level)]) for level in lv.COSTS} for book in BOOKS}
    for book in ("short_bottom", "sell_all", "long_top"):
        s = medium("lgb_ranker", book)
        out.setdefault("worst_cohorts", {})[book] = {str(d.date()): float(v) for d, v in s.nsmallest(5).items()}
        crashes = s.index[((s.index >= T("2008-09-01")) & (s.index <= T("2008-10-31"))) | ((s.index >= T("2020-02-01")) & (s.index <= T("2020-02-29")))]
        out.setdefault("without_crash_cohorts", {})[book] = lv.stats(s.drop(crashes))
    frame = pd.DataFrame({f"{score}/{book}": medium(score, book) for score in SCORES for book in BOOKS}).rename_axis("signal_date")
    return out, frame


def main():
    parser = argparse.ArgumentParser(description="V8 step 8: sequential walk-forward of the long-only design, with short books")
    parser.add_argument("--om-dir", required=True, help="The folder fetch_optionmetrics.py writes")
    args = parser.parse_args()
    code = {**lv.recorded_code(), str(Path(__file__).resolve().relative_to(ROOT)): lv.sha256(__file__)}
    work = Path(tempfile.mkdtemp(prefix="om_joined_"))
    try:
        data = lv.load(joined_folder(Path(args.om_dir), work), "all")
    finally:
        shutil.rmtree(work)
    panel = data["panel"]
    print(f"Panel: {len(panel):,} member rows, {panel['symbol'].nunique()} names", flush=True)
    trades = lv.with_features(lv.trades_for(panel, data), panel)
    days = lv.tradable_signal_days(lv.monthly_signal_days(data["calendar"]), "all")
    monthly = trades[trades["signal_date"].isin(days)]
    print(f"Daily trades: {len(trades):,}; monthly: {len(monthly):,}", flush=True)

    history, scored, vol_gain = folds(panel, trades, monthly)
    found, frame = summary(scored)
    result = {"what": f"The long-only design, with short books, as one sequential walk-forward 1998-2025 ({LABEL}).",
              "run_at": datetime.datetime.now().isoformat(timespec="seconds"),
              "rows": {"panel": int(len(panel)), "names": int(panel["symbol"].nunique()), "daily_trades": int(len(trades)),
                       "monthly_trades": int(len(scored)), "cohorts": int(scored["signal_date"].nunique())},
              "folds": history, **found,
              "vol_model_qlike_gain": {span: lv.one_sided(in_years(vol_gain, *years), 21) for span, years in SPANS.items()},
              "code": code}
    RESULT.write_text(json.dumps(result, indent=2, default=float) + "\n")
    frame.reset_index().to_parquet(COHORTS, index=False)
    primary = found["books"]["lgb_ranker"]
    lv.ledger.record(lv.LEDGER, {"name": "longvol walkforward", "hypothesis": "longvol", "what": f"Sequential walk-forward 1998-2025 ({LABEL}).",
                                 "numbers": {book: {k: primary[book]["1998-2025"][k] for k in ("mean", "t")}
                                             for book in BOOKS + ["long_top_minus_buy_all", "short_bottom_minus_sell_all"]}})
    print(json.dumps({book: {k: round(v, 4) for k, v in primary[book]["1998-2025"].items()} for book in primary}, indent=2))
    print(f"Saved {RESULT}")


if __name__ == "__main__":
    main()
