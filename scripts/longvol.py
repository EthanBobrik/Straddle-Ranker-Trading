"""
V8, step 7: long-only straddles, and new tabular models trained on a fixed split.

    OM=<main checkout>/data/optionmetrics
    python scripts/longvol.py develop --om-dir $OM    # 2008-2016 only: features, labels, walk-forward 2011-2016, final models
    python scripts/longvol.py register                # the claims, the chosen score and the power, hashed into the ledger
    python scripts/longvol.py test --om-dir $OM       # 2017-01-03 to 2025-04-22, once
    python scripts/longvol.py confirm --om-dir $OM    # 1996-2007, once, with the same models

Design, fixed before any data was looked at (the approved plan):
- Every month, on the last trading day on or before the third Friday, score every member; the next day buy
  the ~30-day at-the-money straddle of the top fifth, equal weights, hedge it every 5 closes, hold to expiry.
  Costs: the medium level (half the quoted half-spread, 7 bps per hedge trade). Benchmark: buy every straddle.
- The score is the LightGBM straddle ranker, unless its walk-forward rank IC on 2011-2016 is below that of
  log(HV252 / IV); then log(HV252 / IV).
- Models (saved to runs/v8_models/): a vol model (LightGBM on all features, against the linear har_iv
  reference, both with their QLIKE level shift) and a straddle ranker (LightGBM and ridge on each day's
  percentile ranks of the features, target = the trade's net return at medium cost minus that day's mean).
- Claims, registered before the test, one-sided, Holm over three: T2 the book beats buying every straddle,
  T1 the book makes money, F1 the LightGBM vol model has lower QLIKE than har_iv.

Development reads nothing after 2016-12-31 (bounded), so no label of a later year can be built before the
registration. The held-out runs refuse to start unless the registration is the one in the ledger and no
hashed code or model file has changed; each creates its marker beside the data and a ledger entry before
reading anything held out, and records the claims before anything reported is computed.
"""

import argparse
import datetime
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LinearRegression, Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import presample_run as pr
from breadth_trade import adjusted_closes, straddles
from bridge_optionmetrics import recorded_code
from variance_premium_study import COSTS
from volregime.baselines.har_rv import qlike_level_shift
from volregime.data import om_features as feats
from volregime.data import optionmetrics as om
from volregime.data.surface_factors import trailing_rv_features
from volregime.evaluation.stat_tests import diebold_mariano, per_sample_qlike
from volregime.evaluation.verdict import holm_adjust
from volregime.portfolio.variance_premium import build_trades, positions, rank_ic
from volregime.utils import ledger

LEDGER = ROOT / "runs" / "v8" / "ledger.json"
REGISTRATION = ROOT / "runs" / "v8" / "registration_longvol.json"
DEV_RESULT = ROOT / "runs" / "v8" / "longvol_dev.json"
RESULTS = {"test": ROOT / "runs" / "v8" / "longvol_test.json", "confirm": ROOT / "runs" / "v8" / "longvol_confirm.json"}
MODELS = ROOT / "runs" / "v8_models"
MARKERS = {"test": "longvol_test_started", "confirm": "longvol_confirm_started"}     # beside the data: one start each
STARTED, REGISTERED, CLAIMS, FAILED, DONE = "longvol started", "longvol registration", "longvol claims", "longvol failed", "longvol done"

T = pd.Timestamp
PERIODS = {"develop": (T("2008-01-02"), T("2016-12-31")), "test": (T("2017-01-03"), T("2025-04-22")),
           "confirm": (T("1996-01-02"), T("2007-12-31"))}
READ_END = {"develop": T("2016-12-31"), "test": T("2025-04-22"), "confirm": T("2008-02-29")}
WARMUP = pd.Timedelta(days=400)                 # a year of history for the 252-day features
WF_YEARS = list(range(2011, 2017))
SHARE, DECILE, HEDGE_EVERY, LEVEL = 0.2, 0.1, 5, "medium"
MONTHLY_H = 3                                   # diebold_mariano's h: 2 Newey-West lags on monthly cohorts
TREES = [100, 200, 300, 400, 500, 600]
LGB = dict(n_estimators=max(TREES), num_leaves=15, min_child_samples=500, learning_rate=0.03, colsample_bytree=0.8,
           deterministic=True, force_row_wise=True, random_state=0, n_jobs=4, verbose=-1)
HAR = ["log_rv5", "log_rv21", "log_rv63", "abs_r1"]
REFERENCE = HAR + ["log_iv21"]
FEATURES = HAR + ["log_iv21", "gap21", "gap252", "log_hv252", "term_slope", "skew", "fly", "log_ivol63", "log_ivol252",
                  "log_amihud21", "log_size", "ret_1m", "ret_12m", "log_option_volume21", "option_volume_surprise",
                  "log_put_call21", "option_to_stock", "spread_pct"]
MARKET = ["spy_log_rv21"]           # not SPY implied vol: SPY options start in 2005, so 1996-2004 would have none
VOL_FEATURES = FEATURES + MARKET
SCORES = ["lgb_ranker", "ridge_ranker", "gap252", "vol_gap"]
_NS = "datetime64[ns]"


# ── small pieces ──

def bounded(end, period: str):
    """`end`, if the period may read that far; development never reads past 2016."""
    if T(end) > READ_END[period]:
        raise ValueError(f"{period} may not read past {READ_END[period].date()} (asked for {T(end).date()}).")
    return T(end)


def monthly_signal_days(calendar) -> pd.DatetimeIndex:
    """Per month, the last trading day on or before its third Friday."""
    calendar = pd.DatetimeIndex(sorted(set(pd.DatetimeIndex(calendar))))
    out = []
    for month in pd.period_range(calendar.min(), calendar.max(), freq="M"):
        first = month.start_time
        third_friday = first + pd.Timedelta(days=(4 - first.dayofweek) % 7 + 14)
        open_days = calendar[(calendar >= first) & (calendar <= third_friday)]
        if len(open_days):
            out.append(open_days[-1])
    return pd.DatetimeIndex(out)


def tradable_signal_days(days, period: str) -> pd.DatetimeIndex:
    """The signal days whose ~30-day straddle can expire within the period's data: entry up to 4 days later, expiry up to 37 after."""
    days = pd.DatetimeIndex(days)
    return days[days + pd.Timedelta(days=41) <= READ_END[period]]


def training_days(trades: pd.DataFrame, start) -> pd.DataFrame:
    """Trades of signal days before `start` none of whose trades ends on or after it (the day-demeaned label uses them all)."""
    before = trades[trades["signal_date"] < T(start)]
    return before[before.groupby("signal_date")["expiry_date"].transform("max") < T(start)]


def purge(rows: pd.DataFrame, start, end_col: str) -> pd.DataFrame:
    """The rows whose label ends before `start`."""
    return rows[rows[end_col] < T(start)]


def sha256(path) -> str:
    return pr.sha256(Path(path))


def one_sided(series, h: int) -> dict:
    values = np.asarray(series, dtype="float64")
    t_stat, _ = diebold_mariano(values, np.zeros(len(values)), h=h)
    return {"mean": float(values.mean()), "t": float(t_stat), "p": float(norm.sf(t_stat)), "n": int(len(values))}


def claims(book: pd.Series, everything: pd.Series, loss_candidate, loss_reference, dates) -> dict:
    """T2 book - everything > 0, T1 book > 0 (monthly cohorts), F1 QLIKE of har_iv minus LightGBM > 0 (daily means); Holm over the three."""
    both = pd.concat([book, everything], axis=1, keys=["book", "all"]).dropna()
    daily = pd.Series(np.asarray(loss_reference) - np.asarray(loss_candidate)).groupby(np.asarray(dates)).mean()
    out = {"T2": one_sided(both["book"] - both["all"], MONTHLY_H), "T1": one_sided(both["book"], MONTHLY_H), "F1": one_sided(daily, 21)}
    adjusted = holm_adjust({k: v["p"] for k, v in out.items()})
    for k, v in out.items():
        v["p_holm"] = adjusted[k]
        v["outcome"] = "CONFIRMED" if adjusted[k] < 0.05 and v["mean"] > 0 else "NOT CONFIRMED"
    return out


# ── data ──

def load(om_dir: Path, period: str) -> dict:
    """Member panel with every feature and the vol target, the straddle quotes and the split-proof closes of the period."""
    first, last = PERIODS[period]
    end = bounded(READ_END[period], period)
    folder = om_dir / "presample" if period == "confirm" else om_dir
    start = first - WARMUP
    universe = pd.read_parquet(om_dir / "universe.parquet")
    keep = set(universe.loc[universe["year"].between(first.year, last.year), "secid"].astype("int64")) | {feats.MARKET_SECID}
    mine = lambda t: t[t["secid"].notna() & t["secid"].astype("Int64").isin(keep)]

    secprd = mine(om.read_months(folder / "secprd", columns=["secid", "date", "close", "return", "cfadj", "volume", "shrout"], first=start, end=end))
    stdopd = mine(om.read_months(folder / "stdopd", columns=["secid", "date", "days", "impl_volatility"], first=start, end=end,
                                 filters=[("days", "in", [30, 91])]))
    vsurfd = mine(om.read_months(folder / "vsurfd", columns=["secid", "date", "days", "delta", "impl_volatility"], first=start, end=end))
    years = [om_dir / "opvold" / f"{y}.parquet" for y in range(start.year, end.year + 1)]
    opvold = pd.concat([pd.read_parquet(f, columns=["secid", "date", "cp_flag", "volume"]) for f in years if f.exists()], ignore_index=True)
    opvold = mine(opvold.assign(date=pd.to_datetime(opvold["date"])))
    opvold = opvold[(opvold["date"] >= start) & (opvold["date"] <= end)]

    returns = om.returns(secprd)
    iv = om.log_iv21(stdopd)
    panel = pr.member_panel(returns, iv, universe, first, last)
    panel["date"] = panel["date"].astype(_NS)
    for table in (feats.stock_features(secprd), feats.option_features(stdopd, vsurfd, opvold).drop(columns="log_iv21")):
        panel = panel.merge(table.assign(date=table["date"].astype(_NS)), on=["date", "symbol"], how="left")

    spy_r = returns[returns["symbol"] == feats.MARKET_SECID].set_index("date")["log_return"].sort_index()
    market = pd.DataFrame({"spy_log_rv21": trailing_rv_features(spy_r)["log_rv21"]})
    market.index = pd.DatetimeIndex(market.index).astype(_NS)
    panel = panel.merge(market.rename_axis("date").reset_index(), on="date", how="left")
    panel["gap21"] = panel["log_rv21"] - panel["log_iv21"]
    panel["gap252"] = panel["log_hv252"] - panel["log_iv21"]
    panel["option_to_stock"] = panel["log_option_volume21"] - panel["log_stock_volume21"]

    priced = secprd[secprd["close"].abs() > 0]
    spot = pd.DataFrame({"date": pd.to_datetime(priced["date"]).astype(_NS), "symbol": priced["secid"].astype("int64"), "spot": priced["close"].abs()})
    quotes = straddles(folder, first, end, spot)
    spread = quotes.assign(spread_pct=(quotes["ask"] - quotes["bid"]) / (quotes["ask"] + quotes["bid"]))[["date", "symbol", "spread_pct"]]
    panel = panel.merge(spread, on=["date", "symbol"], how="left")
    panel = feats.ranked(panel, FEATURES).rename(columns={c: f"rank_{c}" for c in FEATURES}).join(panel[FEATURES])
    calendar = pd.DatetimeIndex(sorted(spot["date"].unique()))
    return {"panel": panel, "quotes": quotes, "closes": adjusted_closes(secprd), "calendar": calendar}


def trades_for(signals: pd.DataFrame, data: dict, hedge_every: int = HEDGE_EVERY) -> pd.DataFrame:
    """One long straddle per signal row (next-day entry, held to expiry), net return at medium cost and its day-demeaned label."""
    trades, _ = build_trades(signals[["date", "symbol"]], data["quotes"], data["closes"], hedge_cost_bps=1.0, hedge_every=hedge_every)
    trades = trades.rename(columns={"hedge_cost": "hedge_cost_per_bp"})
    trades["net"] = net_return(trades, LEVEL)
    trades["label"] = trades["net"] - trades.groupby("signal_date")["net"].transform("mean")
    return trades


def net_return(trades: pd.DataFrame, level: str) -> pd.Series:
    fraction, bps = COSTS[level]
    return (trades["gross"] - fraction * trades["half_spread"] - bps * trades["hedge_cost_per_bp"]) / trades["premium"]


def with_features(trades: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    return trades.merge(panel.rename(columns={"date": "signal_date"}), on=["signal_date", "symbol"], how="left", validate="many_to_one")


# ── models ──

RANKED = [f"rank_{c}" for c in FEATURES]


def fit_vol(rows: pd.DataFrame) -> dict:
    rows = rows.dropna(subset=REFERENCE + ["target_rv"])
    y = rows["target_rv"].to_numpy()
    reference = LinearRegression().fit(rows[REFERENCE], y)
    booster = lgb.LGBMRegressor(**LGB).fit(rows[VOL_FEATURES], y)
    shifts = {k: qlike_level_shift(booster.predict(rows[VOL_FEATURES], num_iteration=k), y) for k in TREES}
    return {"reference": reference, "reference_shift": qlike_level_shift(reference.predict(rows[REFERENCE]), y),
            "lgb": booster, "lgb_shifts": shifts, "rows": int(len(rows))}


def predict_vol(model: dict, rows: pd.DataFrame, trees: int) -> tuple[np.ndarray, np.ndarray]:
    reference = model["reference"].predict(rows[REFERENCE]) + model["reference_shift"]
    candidate = model["lgb"].predict(rows[VOL_FEATURES], num_iteration=trees) + model["lgb_shifts"][trees]
    return candidate, reference


def fit_ranker(rows: pd.DataFrame) -> dict:
    rows = rows.dropna(subset=["label"])
    ridge = Ridge(alpha=1.0).fit(rows[RANKED].fillna(0.5), rows["label"])
    booster = lgb.LGBMRegressor(**LGB).fit(rows[RANKED], rows["label"])
    return {"ridge": ridge, "lgb": booster, "rows": int(len(rows))}


def scores(rows: pd.DataFrame, ranker: dict, vol: dict, rank_trees: int, vol_trees: int) -> pd.DataFrame:
    vol_forecast, _ = predict_vol(vol, rows, vol_trees)
    return pd.DataFrame({"lgb_ranker": ranker["lgb"].predict(rows[RANKED], num_iteration=rank_trees),
                         "ridge_ranker": ranker["ridge"].predict(rows[RANKED].fillna(0.5)),
                         "gap252": rows["gap252"].to_numpy(),
                         "vol_gap": vol_forecast - rows["log_iv21"].to_numpy()}, index=rows.index)


def with_scores(frame: pd.DataFrame, found: pd.DataFrame) -> pd.DataFrame:
    """`frame` with the score columns it does not already have (gap252 is both a feature and a score)."""
    return frame.join(found.drop(columns=[c for c in found.columns if c in frame.columns]))


# ── books ──

def cohorts(trades: pd.DataFrame, score: str | None, share: float | None = SHARE, level: str = LEVEL, rule: str = "long_top") -> pd.Series:
    """Mean net return (share of premium) of each monthly cohort's chosen straddles; `score` None = buy every straddle."""
    dates = trades["signal_date"].to_numpy()
    weights = positions(dates, trades[score] if score else np.zeros(len(trades)), "long_all" if score is None else rule, share)
    held = pd.Series(weights).groupby(dates).sum() > 0
    out = pd.Series(weights * net_return(trades, level).to_numpy()).groupby(dates).sum()
    return out[held.reindex(out.index).to_numpy()]


def stats(series: pd.Series, h: int = MONTHLY_H) -> dict:
    s = one_sided(series, h)
    return {**{k: s[k] for k in ("mean", "t", "p", "n")}, "sd": float(series.std()), "median": float(series.median()),
            "worst": float(series.min()), "hit_rate": float((series > 0).mean())}


def book_table(trades: pd.DataFrame, names: list[str]) -> dict:
    everything = cohorts(trades, None)
    out = {"buy_everything": stats(everything)}
    for name in names:
        for label, share in (("quintile", SHARE), ("decile", DECILE)):
            book = cohorts(trades, name, share)
            out[f"{name}/{label}"] = {**stats(book), "minus_everything": stats((book - everything).dropna())}
    return out


# ── develop ──

def walk_forward(panel: pd.DataFrame, trades: pd.DataFrame, monthly: pd.DataFrame) -> dict:
    """Yearly folds 2011-2016: rank IC, QLIKE per tree count, and out-of-sample monthly books of every score."""
    calendar = np.unique(panel["date"].to_numpy())
    folds, books = [], []
    for year in WF_YEARS:
        start, stop = T(f"{year}-01-01"), T(f"{year}-12-31")
        last_train = calendar[max(int(np.searchsorted(calendar, np.datetime64(start))) - 22, 0)]
        vol = fit_vol(panel[panel["date"] <= last_train])
        ranker = fit_ranker(training_days(trades, start))
        test_rows = panel[(panel["date"] >= start) & (panel["date"] <= stop)].dropna(subset=REFERENCE + ["target_rv"])
        test_trades = trades[(trades["signal_date"] >= start) & (trades["signal_date"] <= stop)]
        fold = {"year": year, "vol_rows": vol["rows"], "ranker_rows": ranker["rows"], "qlike": {}, "rank_ic": {}}
        for k in TREES:
            candidate, reference = predict_vol(vol, test_rows, k)
            fold["qlike"][f"lgb_{k}"] = float(per_sample_qlike(candidate, test_rows["target_rv"]).mean())
            fold["rank_ic"][f"lgb_{k}"] = float(rank_ic(test_trades["signal_date"].to_numpy(),
                                                        ranker["lgb"].predict(test_trades[RANKED], num_iteration=k), test_trades["net"].to_numpy()).mean())
            fold["rank_ic"][f"vol_gap_{k}"] = float(rank_ic(test_trades["signal_date"].to_numpy(),
                                                            scores(test_trades, ranker, vol, k, k)["vol_gap"].to_numpy(), test_trades["net"].to_numpy()).mean())
        fold["qlike"]["har_iv"] = float(per_sample_qlike(reference, test_rows["target_rv"]).mean())
        for name in ("ridge_ranker", "gap252"):
            s = scores(test_trades, ranker, vol, TREES[0], TREES[0])[name]
            fold["rank_ic"][name] = float(rank_ic(test_trades["signal_date"].to_numpy(), s.to_numpy(), test_trades["net"].to_numpy()).mean())
        folds.append(fold)
        month = monthly[(monthly["signal_date"] >= start) & (monthly["signal_date"] <= stop)].copy()
        books.append((month, ranker, vol))
    mean = lambda key, name: float(np.mean([f[key][name] for f in folds]))
    rank_trees = max(TREES, key=lambda k: mean("rank_ic", f"lgb_{k}"))
    vol_trees = min(TREES, key=lambda k: mean("qlike", f"lgb_{k}"))
    scored = pd.concat([with_scores(month, scores(month, ranker, vol, rank_trees, vol_trees)) for month, ranker, vol in books])
    ic = {name: mean("rank_ic", name) for name in ("ridge_ranker", "gap252")} | {"lgb_ranker": mean("rank_ic", f"lgb_{rank_trees}"),
                                                                                "vol_gap": mean("rank_ic", f"vol_gap_{vol_trees}")}
    primary = "lgb_ranker" if ic["lgb_ranker"] >= ic["gap252"] else "gap252"
    return {"folds": folds, "rank_trees": rank_trees, "vol_trees": vol_trees, "mean_rank_ic": ic,
            "mean_qlike": {"lgb": mean("qlike", f"lgb_{vol_trees}"), "har_iv": mean("qlike", "har_iv")},
            "primary_score": primary, "books": book_table(scored, SCORES), "_scored": scored}


def save_models(vol: dict, ranker: dict, rank_trees: int, vol_trees: int, extra: dict) -> dict:
    MODELS.mkdir(parents=True, exist_ok=True)
    vol["lgb"].booster_.save_model(str(MODELS / "lgb_vol.txt"), num_iteration=vol_trees)
    ranker["lgb"].booster_.save_model(str(MODELS / "lgb_ranker.txt"), num_iteration=rank_trees)
    linear = {"har_iv": {"features": REFERENCE, "coef": vol["reference"].coef_.tolist(), "intercept": float(vol["reference"].intercept_),
                         "shift": vol["reference_shift"]},
              "ridge_ranker": {"features": RANKED, "coef": ranker["ridge"].coef_.tolist(), "intercept": float(ranker["ridge"].intercept_)},
              "lgb_vol_shift": vol["lgb_shifts"][vol_trees]}
    (MODELS / "linear.json").write_text(json.dumps(linear, indent=2) + "\n")
    meta = {"trained_on": [str(d.date()) for d in PERIODS["develop"]], "features": FEATURES, "vol_features": VOL_FEATURES,
            "rank_trees": rank_trees, "vol_trees": vol_trees, "lgb_params": LGB, "rows": {"vol": vol["rows"], "ranker": ranker["rows"]},
            **extra}
    (MODELS / "models.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(MODELS.glob("*")) if p.is_file()}


def develop(args) -> None:
    code = {**recorded_code(), str(Path(__file__).resolve().relative_to(ROOT)): sha256(__file__)}     # the code that runs, before it runs
    om_dir = Path(args.om_dir)
    data = load(om_dir, "develop")
    panel = data["panel"]
    print(f"Panel: {len(panel):,} member rows, {panel['symbol'].nunique()} names", flush=True)
    trades = with_features(trades_for(panel, data), panel)
    print(f"Daily trades (weekly hedge): {len(trades):,}", flush=True)
    signal_days = monthly_signal_days(data["calendar"])
    monthly = trades[trades["signal_date"].isin(tradable_signal_days(signal_days, "develop"))]
    wf = walk_forward(panel, trades, monthly)
    scored = wf.pop("_scored")
    print(json.dumps({k: wf[k] for k in ("rank_trees", "vol_trees", "mean_rank_ic", "mean_qlike", "primary_score")}, indent=2), flush=True)

    reported = {"daily_hedge": pr.safely(lambda: _daily_hedge(scored, data, panel, wf["primary_score"])),
                "by_year": pr.safely(lambda: _by_year(scored, wf["primary_score"]))}
    vol, ranker = fit_vol(panel), fit_ranker(trades)
    importance = {name: dict(sorted(zip(cols, model.booster_.feature_importance("gain").round(1).tolist()), key=lambda kv: -kv[1]))
                  for name, model, cols in (("vol", vol["lgb"], VOL_FEATURES), ("ranker", ranker["lgb"], RANKED))}
    hashes = save_models(vol, ranker, wf["rank_trees"], wf["vol_trees"], {"primary_score": wf["primary_score"]})
    result = {"what": "Development of the long-only straddle study: 2008-2016 only.",
              "run_at": datetime.datetime.now().isoformat(timespec="seconds"),
              "rows": {"panel": int(len(panel)), "names": int(panel["symbol"].nunique()), "daily_trades": int(len(trades)),
                       "monthly_trades": int(len(monthly)), "monthly_cohorts_2011_2016": int(scored["signal_date"].nunique())},
              "walk_forward": wf, "reported": reported, "importance_gain": importance, "model_files": hashes,
              "inputs": {"universe.parquet": sha256(om_dir / "universe.parquet")}, "code": code}
    DEV_RESULT.write_text(json.dumps(result, indent=2) + "\n")
    primary = wf["books"][f"{wf['primary_score']}/quintile"]
    ledger.record(LEDGER, {"name": "longvol develop", "hypothesis": "longvol",
                           "what": "Walk-forward 2011-2016 of every score and book variant; final models on 2008-2016.",
                           "numbers": {"primary_score": wf["primary_score"], "mean_rank_ic": wf["mean_rank_ic"], "mean_qlike": wf["mean_qlike"],
                                       "books_mean": {k: v["mean"] for k, v in wf["books"].items()},
                                       "primary_minus_everything": primary["minus_everything"]["mean"]}})
    print(f"Saved {DEV_RESULT} and {MODELS}")


def _daily_hedge(scored: pd.DataFrame, data: dict, panel: pd.DataFrame, primary: str) -> dict:
    daily = with_features(trades_for(scored.rename(columns={"signal_date": "date"})[["date", "symbol"]], data, hedge_every=1), panel)
    if primary not in daily:
        daily = daily.merge(scored[["signal_date", "symbol", primary]], on=["signal_date", "symbol"])
    return {"book": stats(cohorts(daily, primary)), "buy_everything": stats(cohorts(daily, None))}


def _by_year(trades: pd.DataFrame, score: str) -> dict:
    book, everything = cohorts(trades, score), cohorts(trades, None)
    year = lambda s: {str(y): float(v) for y, v in s.groupby(s.index.year).mean().items()}
    return {"book": year(book), "buy_everything": year(everything)}


# ── register ──

def register(args) -> None:
    if any(e.get("name", "").startswith(STARTED) for e in ledger.read(LEDGER)):
        raise SystemExit("A held-out run has started: the registration is fixed. Nothing was registered.")
    dev = json.loads(DEV_RESULT.read_text())
    changed = pr.other_code({**dev["code"], **dev["model_files"]})
    if changed:
        raise SystemExit(f"Develop ran with other code or models than are here now ({', '.join(changed)}): run develop again.")
    wf = dev["walk_forward"]
    primary = wf["primary_score"]
    book = wf["books"][f"{primary}/quintile"]
    n_test = len(tradable_signal_days(monthly_signal_days(pd.bdate_range(*PERIODS["test"])), "test"))
    detectable = lambda sd, alpha: float((norm.isf(alpha) + norm.isf(0.2)) * sd / np.sqrt(n_test))     # one-sided, 80% power
    reg = {"what": "Long-only straddle study: the claims, fixed before the 2017-2025 test and the 1996-2007 confirmation.",
           "registered_at": datetime.datetime.now().isoformat(timespec="seconds"),
           "periods": {k: [str(a.date()), str(b.date())] for k, (a, b) in PERIODS.items()},
           "design": {"entry": "monthly: last trading day on or before the third Friday, entry the next day", "hedge_every": HEDGE_EVERY,
                      "share": SHARE, "cost_level": LEVEL, "primary_score": primary, "rank_trees": wf["rank_trees"], "vol_trees": wf["vol_trees"]},
           "claims": {"T2": "the book's mean monthly net return minus that of buying every straddle is above zero",
                      "T1": "the book's mean monthly net return is above zero",
                      "F1": "LightGBM vol model (+ level shift) has lower QLIKE than har_iv (+ level shift)"},
           "rule": "one-sided; T1, T2 on monthly cohorts with 2 Newey-West lags, F1 on daily mean QLIKE differences with 20 lags; "
                   "Holm over the three; CONFIRMED if Holm p < 0.05 and the mean is above zero. The same rule in both periods.",
           "power": {"walk_forward_cohort_sd": {"book": book["sd"], "minus_everything": book["minus_everything"]["sd"]},
                     "test_cohorts": n_test,
                     "detectable_mean": {f"alpha_{a:.4f}": {"T1": detectable(book["sd"], a), "T2": detectable(book["minus_everything"]["sd"], a)}
                                         for a in (0.05, 0.05 / 3)},
                     "note": "iid cohort sd from the walk-forward; the test uses HAC and Holm, so alpha is between 0.05/3 and 0.05"},
           "dev_result_sha256": sha256(DEV_RESULT),
           "versions": versions(), "inputs": dev.get("inputs", {}),
           "hashes": {**dev["model_files"], **dev["code"]}}
    REGISTRATION.write_text(json.dumps(reg, indent=2) + "\n")
    ledger.record(LEDGER, {"name": REGISTERED, "hypothesis": "longvol", "what": f"Claims T2, T1, F1 registered; primary score {primary}.",
                           "numbers": {"sha256": sha256(REGISTRATION), "detectable_mean": reg["power"]["detectable_mean"]}})
    print(f"Saved {REGISTRATION}")


# ── the held-out runs ──

def versions() -> dict:
    return {**pr.versions(), "lightgbm": lgb.__version__}


def check_before(om_dir: Path, period: str) -> dict:
    if (Path(om_dir) / MARKERS[period]).exists() or any(e.get("name") == f"{STARTED} {period}" for e in ledger.read(LEDGER)):
        raise SystemExit(f"The {period} run has already been started. It is run once.")
    if not REGISTRATION.exists():
        raise SystemExit("Register first. Nothing was run.")
    entries = [e for e in ledger.read(LEDGER) if e.get("name") == REGISTERED]
    if not entries or entries[-1].get("numbers", {}).get("sha256") != sha256(REGISTRATION):
        raise SystemExit("The registration is not the one in the ledger. Nothing was run.")
    reg = json.loads(REGISTRATION.read_text())
    changed = [name for name, digest in reg["hashes"].items() if not (ROOT / name).exists() or sha256(ROOT / name) != digest]
    if changed:
        raise SystemExit(f"Changed since the registration: {', '.join(changed)}. Nothing was run.")
    if reg.get("versions", versions()) != versions():
        raise SystemExit(f"Package versions changed since the registration: {reg['versions']} then, {versions()} now. Nothing was run.")
    moved = [name for name, digest in reg.get("inputs", {}).items() if sha256(Path(om_dir) / name) != digest]
    if moved:
        raise SystemExit(f"Inputs changed since the registration: {', '.join(moved)}. Nothing was run.")
    return reg


def start(om_dir: Path, period: str) -> None:
    marker = Path(om_dir) / MARKERS[period]
    with open(marker, "x") as f:
        f.write(datetime.datetime.now().isoformat(timespec="seconds") + "\n")
    try:
        ledger.record(LEDGER, {"name": f"{STARTED} {period}", "hypothesis": "longvol", "what": f"Checks passed; the {period} data are read next. Run once."})
    except BaseException:
        marker.unlink()
        raise


def load_models() -> dict:
    linear = json.loads((MODELS / "linear.json").read_text())
    meta = json.loads((MODELS / "models.json").read_text())
    return {"vol": lgb.Booster(model_file=str(MODELS / "lgb_vol.txt")), "ranker": lgb.Booster(model_file=str(MODELS / "lgb_ranker.txt")),
            "linear": linear, "meta": meta}


def held_out_scores(rows: pd.DataFrame, models: dict) -> pd.DataFrame:
    lin = models["linear"]
    vol = models["vol"].predict(rows[VOL_FEATURES]) + lin["lgb_vol_shift"]
    return pd.DataFrame({"lgb_ranker": models["ranker"].predict(rows[RANKED]),
                         "ridge_ranker": rows[RANKED].fillna(0.5).to_numpy() @ np.array(lin["ridge_ranker"]["coef"]) + lin["ridge_ranker"]["intercept"],
                         "gap252": rows["gap252"].to_numpy(), "vol_gap": vol - rows["log_iv21"].to_numpy(),
                         "vol_lgb": vol,
                         "vol_har_iv": rows[REFERENCE].to_numpy() @ np.array(lin["har_iv"]["coef"]) + lin["har_iv"]["intercept"] + lin["har_iv"]["shift"]},
                        index=rows.index)


def evaluate_period(om_dir: Path, period: str, reg: dict, on_claims=None) -> dict:
    first, last = PERIODS[period]
    models = load_models()
    primary = reg["design"]["primary_score"]
    data = load(om_dir, period)
    panel = data["panel"]
    signal_days = monthly_signal_days(data["calendar"])
    signals = panel[panel["date"].isin(tradable_signal_days(signal_days, period)) & (panel["date"] >= first) & (panel["date"] <= last)]
    monthly = with_features(trades_for(signals, data), panel)
    monthly = with_scores(monthly, held_out_scores(monthly, models))
    vol_rows = panel[(panel["date"] >= first) & (panel["date"] <= last)].dropna(subset=REFERENCE + MARKET + ["target_rv"])
    vol = held_out_scores(vol_rows, models)
    truth = vol_rows["target_rv"].to_numpy()
    book, everything = cohorts(monthly, primary), cohorts(monthly, None)
    found = claims(book, everything, per_sample_qlike(vol["vol_lgb"], truth), per_sample_qlike(vol["vol_har_iv"], truth), vol_rows["date"].to_numpy())
    if on_claims:
        on_claims(found)

    def extras():
        out = {"books": pr.safely(lambda: book_table(monthly, SCORES)), "by_year": pr.safely(lambda: _by_year(monthly, primary)),
               "costs": pr.safely(lambda: {lv: {"book": stats(cohorts(monthly, primary, level=lv)), "buy_everything": stats(cohorts(monthly, None, level=lv))}
                                           for lv in COSTS}),
               "daily_hedge": pr.safely(lambda: _daily_hedge(monthly, data, panel, primary))}
        crash = book.index[(book.index >= T("2020-02-01")) & (book.index <= T("2020-02-29"))]
        out["without_feb_2020_cohort"] = {"book": stats(book.drop(crash)), "minus_everything": stats((book - everything).dropna().drop(crash))}
        out["beta_to_buying_everything"] = float(np.polyfit(everything.reindex(book.index), book, 1)[0])
        chosen = monthly[positions(monthly["signal_date"].to_numpy(), monthly[primary], "long_top", SHARE) > 0]
        out["book_detail"] = {"names_per_cohort": float(chosen.groupby("signal_date").size().mean()),
                              "spread_cost_pct": float(100 * (COSTS[LEVEL][0] * chosen["half_spread"] / chosen["premium"]).mean()),
                              "hedge_cost_pct": float(100 * (COSTS[LEVEL][1] * chosen["hedge_cost_per_bp"] / chosen["premium"]).mean()),
                              "net_per_vega_point": float((chosen["net"] * chosen["premium"] / (chosen["vega"] / 100)).mean())}
        out["signals"] = {"member_rows_on_signal_days": int(len(signals)), "traded": int(len(monthly)),
                          "no_straddle_or_path": int(len(signals) - len(monthly))}
        tight = monthly[monthly["spread_pct"] <= monthly.groupby("signal_date")["spread_pct"].transform("median")]
        out["tight_spread_half"] = {"book": stats(cohorts(tight, primary)), "buy_everything": stats(cohorts(tight, None))}
        if period == "confirm":
            out["halves"] = {name: {"book": stats(book[(book.index >= a) & (book.index <= b)]),
                                    "minus_everything": stats((book - everything).dropna()[lambda s: (s.index >= a) & (s.index <= b)])}
                             for name, (a, b) in (("1996_2001", (T("1996-01-01"), T("2001-12-31"))), ("2002_2007", (T("2002-01-01"), T("2007-12-31"))))}
        return out

    return {"period": [str(first.date()), str(last.date())], "primary_score": primary, "cohorts": int(len(book)),
            "trades": int(len(monthly)), "vol_rows": int(len(vol_rows)), "claims": found, "reported": pr.safely(extras)}


def held_out(args, period: str) -> None:
    om_dir = Path(args.om_dir)
    reg = check_before(om_dir, period)
    start(om_dir, period)

    def record(found: dict) -> None:
        ledger.record(LEDGER, {"name": f"{CLAIMS} {period}", "hypothesis": "longvol", "what": f"T2, T1, F1 scored on the {period} period.",
                               "numbers": {k: {m: v[m] for m in ("mean", "t", "p", "p_holm")} for k, v in found.items()},
                               "verdict": ", ".join(f"{k} {v['outcome']}" for k, v in found.items())})

    try:
        result = {"run_at": datetime.datetime.now().isoformat(timespec="seconds"), "registration_sha256": sha256(REGISTRATION),
                  **evaluate_period(om_dir, period, reg, on_claims=record)}
        with open(RESULTS[period], "x") as f:
            json.dump(result, f, indent=2)
    except BaseException as error:
        ledger.record(LEDGER, {"name": f"{FAILED} {period}", "hypothesis": "longvol", "what": f"{type(error).__name__}: {error}"})
        raise
    ledger.record(LEDGER, {"name": f"{DONE} {period}", "hypothesis": "longvol", "what": f"The {period} run, scored once.",
                           "verdict": ", ".join(f"{k} {v['outcome']}" for k, v in result["claims"].items())})
    print(json.dumps({k: result[k] for k in ("cohorts", "trades", "claims")}, indent=2))
    print(f"Saved {RESULTS[period]}")


def main():
    parser = argparse.ArgumentParser(description="V8 step 7: long-only straddles and new tabular models")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, action in (("develop", develop), ("register", register),
                         ("test", lambda a: held_out(a, "test")), ("confirm", lambda a: held_out(a, "confirm"))):
        command = commands.add_parser(name)
        if name != "register":
            command.add_argument("--om-dir", required=True, help="The folder fetch_optionmetrics.py writes")
        command.set_defaults(action=action)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
