"""
V8, step 12: does the straddle ranker gain from knowing when earnings are announced? Exploratory, like step 10.

    OM=<main checkout>/data/optionmetrics       # with earnings_ibes.parquet from scripts/fetch_earnings.py
    python scripts/earnings_v8.py --om-dir $OM

An announcement belongs to the secid whose OptionMetrics CUSIP matched its I/B/E/S CUSIP on the announcement day
(a secid's first CUSIP also covers the 400 days before OptionMetrics lists it, so 1995 announcements project into
1996). Its reaction day follows src/volregime/data/earnings.py: the same session before 16:00, the next one at or
after (an unknown time counts as before the open).

Features of each straddle (signal day d, entry the next session, held to expiry):
    life     1 if a reaction day falls after the entry session and on or before expiry
    days     calendar days from d to the next reaction day after d (missing beyond 120)
    recent   1 if an actual reaction day fell within the 30 days up to d
A name I/B/E/S does not cover gets missing values, not zeros. Two versions of life and days:
    projected  from each actual announcement moved 364 days later (same weekday and hour): known on day d
    actual     from the actual announcements: look-ahead, an upper bound on what knowing the dates could add
                (most dates are announced a few weeks ahead, so the truth is close to this for many straddles)
Models, refitted each year exactly like the walk-forward's ranker (scripts/explore_v8.py): base (its features),
projected (+ projected life, days and actual recent), actual (+ actual life, days and recent).
"""

import argparse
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

import explore_v8 as ex
import longvol as lv
import longvol_walkforward as wf
from cost_study import tight
from volregime.data.earnings import reaction_days
from volregime.portfolio.variance_premium import rank_ic
from volregime.utils import ledger

T = pd.Timestamp
BACKFILL, YEAR_LATER, HORIZON, RECENT = 400, 364, 120, 30
IBES = "earnings_ibes.parquet"
PROJECTED = ["proj_life", "proj_days", "act_recent"]
ACTUAL = ["act_life", "act_days", "act_recent"]
MODELS = {"base": lv.RANKED, "projected": lv.RANKED + [f"rank_{c}" for c in PROJECTED],
          "actual": lv.RANKED + [f"rank_{c}" for c in ACTUAL]}
LABEL = ex.LABEL + "; the 'actual' model uses announcement dates before they were known"
RESULT = ROOT / "runs" / "v8" / "earnings.json"


def link(secnmd: pd.DataFrame, ibes: pd.DataFrame) -> pd.DataFrame:
    """[secid, announced]: each I/B/E/S announcement under the secid that carried its CUSIP that day, once each."""
    names = secnmd.dropna(subset=["secid", "cusip"]).assign(secid=lambda f: f["secid"].astype("int64"),
                                                            effect_date=lambda f: pd.to_datetime(f["effect_date"]))
    names = names.sort_values(["secid", "effect_date"])
    names["until"] = names.groupby("secid")["effect_date"].shift(-1).fillna(T("2262-01-01"))
    first = names.groupby("secid")["effect_date"].transform("min")
    back = first - pd.Timedelta(days=BACKFILL)
    # a reused CUSIP goes back no further than the day its previous holder gave it up
    other = names[["secid", "cusip", "until"]].rename(columns={"secid": "other", "until": "gave_up"})
    pairs = names.reset_index().merge(other, on="cusip")
    pairs = pairs[(pairs["other"] != pairs["secid"]) & (pairs["gave_up"] <= pairs["effect_date"])]
    back = pd.concat([back, pairs.groupby("index")["gave_up"].max().reindex(names.index)], axis=1).max(axis=1)
    names["since"] = names["effect_date"].where(names["effect_date"] > first, back)
    times = pd.to_timedelta(ibes["anntims"].fillna("00:00:00").astype(str))
    rows = pd.DataFrame({"cusip": ibes["cusip"].astype(str), "announced": pd.to_datetime(ibes["anndats"]) + times})
    both = rows.merge(names[["secid", "cusip", "since", "until"]], on="cusip")
    both = both[(both["announced"] >= both["since"]) & (both["announced"] < both["until"])]
    return both[["secid", "announced"]].drop_duplicates().sort_values(["secid", "announced"]).reset_index(drop=True)


def project(announced: pd.Series) -> pd.Series:
    """Each announcement moved to the same weekday and hour a year later."""
    return announced + pd.Timedelta(days=YEAR_LATER)


def features(rows: pd.DataFrame, reactions: dict, prefix: str) -> pd.DataFrame:
    """life, days and recent (module docstring) of each row from that name's sorted reaction days; missing for an uncovered name."""
    out = pd.DataFrame(np.nan, index=rows.index, columns=[f"{prefix}_life", f"{prefix}_days", f"{prefix}_recent"])
    for symbol, g in rows.groupby("symbol"):
        days = reactions.get(symbol)
        if days is None or len(days) == 0:
            continue
        days = pd.DatetimeIndex(days).sort_values()
        signal, entry, expiry = (pd.DatetimeIndex(g[c]) for c in ("signal_date", "entry_date", "expiry_date"))
        n = len(days)
        after_entry = days.searchsorted(entry, side="right")
        first = days[np.minimum(after_entry, n - 1)]
        life = (after_entry < n) & (first <= expiry)
        after_signal = days.searchsorted(signal, side="right")
        ahead = (days[np.minimum(after_signal, n - 1)] - signal).days.to_numpy(dtype="float64")
        ahead = np.where((after_signal < n) & (ahead <= HORIZON), ahead, np.nan)
        last = after_signal - 1
        recent = (last >= 0) & ((signal - days[np.maximum(last, 0)]).days <= RECENT)
        out.loc[g.index] = np.column_stack([life.astype("float64"), ahead, np.asarray(recent, dtype="float64")])
    return out


def coverage(rows: pd.DataFrame, actual: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    Known on each row's signal day d: covered = the name had an actual reaction day in the 400 days up to d;
    projectable = covered, and its first one is at least 319 days before d (a year less the 45 days a projection may run early).
    """
    covered, projectable = np.zeros(len(rows), dtype=bool), np.zeros(len(rows), dtype=bool)
    where = pd.Series(np.arange(len(rows)), index=rows.index)
    for symbol, g in rows.groupby("symbol"):
        days = actual.get(symbol)
        if days is None or len(days) == 0:
            continue
        days = pd.DatetimeIndex(days).sort_values()
        signal = pd.DatetimeIndex(g["signal_date"])
        last = days.searchsorted(signal, side="right") - 1
        seen = (last >= 0) & ((signal - days[np.maximum(last, 0)]).days < BACKFILL)
        i = where[g.index].to_numpy()
        covered[i] = seen
        projectable[i] = seen & (days[0] <= signal - pd.Timedelta(days=YEAR_LATER - 45))
    return covered, projectable


def with_earnings(trades: pd.DataFrame, announced: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """The trades with projected and actual features and each day's percentile rank of them (rank_*)."""
    actual, projected = {}, {}
    for secid, g in announced.groupby("secid"):
        actual[secid] = reaction_days(g["announced"], calendar)
        projected[secid] = reaction_days(project(g["announced"]), calendar)
    covered, projectable = coverage(trades, actual)                    # before coverage, "no earnings" and "not covered" look the same
    act = features(trades, actual, "act")
    act = act.where(np.broadcast_to(covered[:, None], act.shape))
    proj = features(trades, projected, "proj")[["proj_life", "proj_days"]]
    proj = proj.where(np.broadcast_to(projectable[:, None], proj.shape))
    out = trades.join(act).join(proj)
    ranks = {f"rank_{c}": out.groupby("signal_date")[c].rank(pct=True) for c in sorted(set(PROJECTED + ACTUAL))}
    return out.assign(**ranks)


def folds(panel: pd.DataFrame, trades: pd.DataFrame, monthly: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
    """The walk-forward (same rows, purge and tree choice as scripts/explore_v8.py) for each feature set in MODELS."""
    history, scored = [], []
    for year in wf.YEARS:
        start, stop = T(f"{year}-01-01"), min(T(f"{year}-12-31"), wf.LAST)
        trees = {m: wf.choose(history, f"ic_{m}", wf.DEFAULT_TREES, max) for m in MODELS}
        _, train = wf.training_rows(panel, trades, year)
        train = train.dropna(subset=["label"])
        _, chosen = wf.selection_rows(panel, trades, year)
        dates, net = chosen["signal_date"].to_numpy(), chosen["net"].to_numpy()
        month = monthly[(monthly["signal_date"] >= start) & (monthly["signal_date"] <= stop)].copy()
        fold = {"year": year, "trees": trees}
        for m, cols in MODELS.items():
            model = lgb.LGBMRegressor(**lv.LGB).fit(train[cols], train["label"])
            fold[f"ic_{m}"] = {k: float(rank_ic(dates, model.predict(chosen[cols], num_iteration=k), net).mean()) for k in lv.TREES}
            month[m] = model.predict(month[cols], num_iteration=trees[m])
        scored.append(month)
        history.append(fold)
        print(f"  {year}: rank IC " + ", ".join(f"{m} {fold[f'ic_{m}'][trees[m]]:+.4f}" for m in MODELS), flush=True)
    return history, pd.concat(scored, ignore_index=True)


def diagnostics(scored: pd.DataFrame, announced: pd.DataFrame, calendar: pd.DatetimeIndex) -> dict:
    """Coverage, how often the projected date is right, and what straddles over earnings earn."""
    covered = scored["act_life"].notna()
    gaps = []
    for _, g in announced.groupby("secid"):
        act, proj = reaction_days(g["announced"], calendar), reaction_days(project(g["announced"]), calendar)
        if len(act) and len(proj):
            pos = calendar.searchsorted(act)
            made = calendar.searchsorted(proj)
            made = made[made <= pos[-1] + 7]                              # not projections past the name's last announcement
            if len(made):
                gaps.extend(np.abs(made[:, None] - pos[None, :]).min(axis=1).tolist())
    gaps = np.asarray(gaps)
    by_life = scored[covered].assign(ret=scored["gross"] / scored["premium"]).groupby("act_life")[["ret", "net"]].mean()
    both = scored[covered & scored["proj_life"].notna()]
    return {"covered_share": float(covered.mean()),
            "covered_share_by_span": {span: float(covered[scored["signal_date"].dt.year.between(*years)].mean()) for span, years in wf.SPANS.items()},
            "act_life_share": float(scored.loc[covered, "act_life"].mean()),
            "projected_within_sessions": {str(k): float((gaps <= k).mean()) for k in (0, 1, 3, 7)} if len(gaps) else {},
            "projected_life_matches_actual": float((both["proj_life"] == both["act_life"]).mean()),
            "mean_by_actual_life": {str(int(k)): {"gross": float(v["ret"]), "net_medium": float(v["net"])} for k, v in by_life.iterrows()}}


def books(scored: pd.DataFrame) -> tuple[dict, dict]:
    found, series = {}, {}
    for f_name, share in ex.FILTERS.items():
        for m in MODELS:
            frame = scored.assign(eligible=tight(scored, m, share))
            weights = ex.book_weights(frame, "eligible")
            for book in ("top10", "top20"):
                series[f"{m}/{f_name}/{book}"] = ex.book_series(frame, weights[book], lv.LEVEL, 30)
                found[f"{m}/{f_name}/{book}"] = {level: lv.stats(ex.book_series(frame, weights[book], level, 30)) for level in lv.COSTS}
        for rule, keep in (("avoid", 0.0), ("only", 1.0)):                     # the base ranker, on straddles without (with) a projected reaction
            frame = scored.assign(eligible=np.where(scored["proj_life"] == keep, tight(scored, "base", share), np.nan))
            w = ex.book_weights(frame, "eligible")["top20"]
            series[f"base/{f_name}/{rule}_projected"] = ex.book_series(frame, w, lv.LEVEL, 30)
            found[f"base/{f_name}/{rule}_projected"] = {level: lv.stats(ex.book_series(frame, w, level, 30)) for level in lv.COSTS}
    return found, series


def main():
    parser = argparse.ArgumentParser(description="V8 step 12: earnings dates in the straddle ranker")
    parser.add_argument("--om-dir", required=True, help="The folder fetch_optionmetrics.py and fetch_earnings.py write")
    args = parser.parse_args()
    om_dir = Path(args.om_dir)
    code = {**lv.recorded_code(), str(Path(__file__).resolve().relative_to(ROOT)): lv.sha256(__file__)}
    announced = link(pd.read_parquet(om_dir / "meta" / "secnmd.parquet"), pd.read_parquet(om_dir / IBES))
    print(f"{len(announced):,} announcements of {announced['secid'].nunique():,} secids", flush=True)
    work = Path(tempfile.mkdtemp(prefix="om_joined_"))
    try:
        data = lv.load(wf.joined_folder(om_dir, work), "all")
    finally:
        shutil.rmtree(work)
    panel, calendar = data["panel"], data["calendar"]
    trades = with_earnings(lv.with_features(lv.trades_for(panel, data), panel), announced, calendar)
    monthly = trades[trades["signal_date"].isin(ex.tradable(lv.monthly_signal_days(calendar), 30))]
    history, scored = folds(panel, trades, monthly)
    saved = pd.read_parquet(wf.COHORTS).set_index("signal_date")["lgb_ranker/long_top"]
    again = ex.book_series(scored, ex.book_weights(scored, "base")["top20"], lv.LEVEL, 30)
    assert len(again) == len(saved) and np.allclose(again.reindex(saved.index), saved), "the base model must be the walk-forward's ranker"

    found, series = books(scored)
    ic = {m: [f[f"ic_{m}"][f["trees"][m]] for f in history] for m in MODELS}
    gain = {m: lv.one_sided(pd.Series(np.subtract(ic[m], ic["base"])), 1) for m in MODELS if m != "base"}
    result = {"what": f"Earnings dates in the straddle ranker ({LABEL}).", "run_at": datetime.datetime.now().isoformat(timespec="seconds"),
              "rows": {"announcements": int(len(announced)), "secids": int(announced["secid"].nunique()), "monthly_trades": int(len(scored))},
              "diagnostics": diagnostics(scored, announced, calendar),
              "rank_ic": {m: {"mean": float(np.mean(v)), "years_positive": int(np.sum(np.asarray(v) > 0)), "by_year": v} for m, v in ic.items()},
              "ic_gain_over_base": gain, "folds": history, "books": found, "code": code}
    RESULT.write_text(json.dumps(result, indent=2, default=float) + "\n")
    pd.DataFrame(series).rename_axis("signal_date").reset_index().to_parquet(RESULT.with_name("earnings_cohorts.parquet"), index=False)
    ledger.record(lv.LEDGER, {"name": "earnings v8", "hypothesis": "exploration", "what": f"{len(found)} books with earnings features ({LABEL}).",
                              "numbers": {"rank_ic": {m: result["rank_ic"][m]["mean"] for m in MODELS},
                                          "books": {k: {s: v["medium"][s] for s in ("mean", "t")} for k, v in found.items()}}})
    print(json.dumps({"rank_ic": {m: round(result["rank_ic"][m]["mean"], 4) for m in MODELS}, "ic_gain": gain}, indent=2))
    for k, v in found.items():
        print(f"{k:34s} medium {100 * v['medium']['mean']:+.2f}% (t {v['medium']['t']:.2f})")
    print(f"Saved {RESULT}")


if __name__ == "__main__":
    main()
