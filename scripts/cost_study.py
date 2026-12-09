"""
V8, step 9: what the walk-forward's books earn when trading costs less. Exploratory: every year has been seen.

    python scripts/cost_study.py register                  # writes the design down; refused once the study has run
    python scripts/cost_study.py run --om-dir $OM          # once; refused if the code or design changed since `register`

The picks are the walk-forward's (scripts/longvol_walkforward.py): the same yearly LightGBM rankers, trained on the
weekly-hedged medium-cost label, score the same monthly straddles. Only two things change:
    hedge    how each straddle is delta-hedged: every 1, 5 (the walk-forward's), 10 or 21 closes, or only when the
             hedge has drifted more than 0.10 or 0.20 shares per straddle from the straddle's delta
    names    all of them, or only the tighter half of each day by the straddle's quoted spread on the signal day

Claim family: for each of the 12 variants, the long top-fifth book earns more than 0 a month at medium costs
(one-sided, HAC with 2 lags on monthly cohorts), Holm over the 12. The other books and cost levels are descriptive.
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
import longvol_walkforward as wf
from volregime.portfolio.straddle import DAYS_PER_YEAR, _held, straddle_delta, straddle_value
from volregime.portfolio.variance_premium import spot_path
from volregime.utils import ledger

HEDGES = {"daily": {"every": 1}, "weekly": {"every": 5}, "every_10": {"every": 10}, "every_21": {"every": 21},
          "band_0.10": {"band": 0.10}, "band_0.20": {"band": 0.20}}
FILTERS = {"all": None, "tight_half": 0.5}
SCORE, BOOK, ALPHA = "lgb_ranker", "long_top", 0.05
CLAIM = "long top-fifth book > 0 a month at medium costs, one-sided, HAC 2 lags, Holm over the 12 variants"
LABEL = "exploratory: every year has been seen by the registered tests and the walk-forward"
REGISTRATION = ROOT / "runs" / "v8" / "registration_costs.json"
RESULT = ROOT / "runs" / "v8" / "cost_study.json"
COHORTS = ROOT / "runs" / "v8" / "cost_study_cohorts.parquet"
LEDGER = lv.LEDGER
STARTED = "cost study started"
MARKER = "cost_study_started"           # beside the data, so a run in another checkout (its own ledger) is refused too


# ── hedging and names ──

def banded(delta: np.ndarray, band: float) -> np.ndarray:
    """The hedge carried after each close but the last: reset to the straddle's delta only when it has drifted more than `band`."""
    held = np.empty(len(delta) - 1)
    held[0] = delta[0]
    for i in range(1, len(held)):
        held[i] = delta[i] if abs(delta[i] - held[i - 1]) > band else held[i - 1]
    return held


def reprice(trades: pd.DataFrame, closes: dict, hedge: dict) -> pd.DataFrame:
    """Gross P&L and hedge cost per bp of each trade (same entry, same vol as build_trades) under another hedge."""
    gross, cost = [], []
    for t in trades[["symbol", "entry_date", "expiration", "spot", "strike", "sigma"]].itertuples(index=False):
        spot = spot_path(closes[t.symbol], t.entry_date, t.expiration, t.spot).to_numpy()
        tau = (len(spot) - 1 - np.arange(len(spot))) / DAYS_PER_YEAR
        delta = straddle_delta(spot, t.strike, t.sigma, tau)
        held = banded(delta, hedge["band"]) if "band" in hedge else _held(delta, hedge["every"])
        gross.append(float((np.diff(straddle_value(spot, t.strike, t.sigma, tau)) - held * np.diff(spot)).sum()))
        cost.append(float(1e-4 * (np.abs(np.diff(held, prepend=0.0)) * spot[:-1]).sum()))
    return pd.DataFrame({"gross": gross, "hedge_cost_per_bp": cost}, index=trades.index)


def tight(frame: pd.DataFrame, score: str, share: float | None) -> np.ndarray:
    """The score where the name is in the tightest `share` of its day by quoted spread (NaN elsewhere); `None` keeps every name."""
    if share is None:
        return frame[score].to_numpy(dtype="float64")
    rank = frame.groupby("signal_date")["spread_pct"].rank(pct=True)
    return np.where(rank <= share, frame[score], np.nan)


# ── written down first ──

def design() -> dict:
    return json.loads(json.dumps({"hedges": HEDGES, "filters": FILTERS, "score": SCORE, "book": BOOK, "share": lv.SHARE,
                                  "level": lv.LEVEL, "costs": lv.COSTS, "claim": CLAIM, "alpha": ALPHA, "label": LABEL}))


def code_hashes() -> dict:
    """Every loaded src/ and scripts/ module and the frozen configs (the walk-forward's convention), and this script."""
    return {**lv.recorded_code(), str(Path(__file__).resolve().relative_to(ROOT)): lv.sha256(__file__)}


def started() -> bool:
    return any(e.get("name") == STARTED for e in ledger.read(LEDGER))


def register(force: bool = False) -> None:
    if started():
        sys.exit("The cost study has already run; its design is fixed.")
    if REGISTRATION.exists() and not force:
        sys.exit(f"{REGISTRATION} exists; pass --force to write it again.")
    REGISTRATION.write_text(json.dumps({"registered_at": datetime.datetime.now().isoformat(timespec="seconds"),
                                        "design": design(), "code": code_hashes()}, indent=2) + "\n")
    ledger.record(LEDGER, {"name": "cost study registration", "hypothesis": "costs", "what": f"Design written before the run ({LABEL}).",
                           "numbers": {"variants": len(HEDGES) * len(FILTERS)}})


def check_registered(om_dir: Path) -> None:
    if started() or (Path(om_dir) / MARKER).exists():
        sys.exit("The cost study has already run once; it is not run again.")
    if not REGISTRATION.exists():
        sys.exit("Register the design first: python scripts/cost_study.py register")
    saved = json.loads(REGISTRATION.read_text())
    if saved["code"] != code_hashes() or saved["design"] != design():
        sys.exit("The code or the design changed since registration; register again before running.")


def mark_started(om_dir: Path) -> None:
    with open(Path(om_dir) / MARKER, "x") as f:
        f.write(datetime.datetime.now().isoformat(timespec="seconds") + "\n")
    ledger.record(LEDGER, {"name": STARTED, "hypothesis": "costs", "what": "Registration matched and the rebuilt walk-forward is the saved one; the 12 variants are priced next. Run once."})


# ── run ──

def variant_books(priced: pd.DataFrame, share: float | None) -> dict:
    frame = priced.assign(eligible=tight(priced, SCORE, share))
    w = wf.weights(frame, "eligible")
    return {(book, level): wf.cohort_returns(frame, w[book], level) for book in wf.BOOKS for level in lv.COSTS}


def run(om_dir: Path) -> None:
    check_registered(om_dir)
    work = Path(tempfile.mkdtemp(prefix="om_joined_"))
    try:
        data = lv.load(wf.joined_folder(Path(om_dir), work), "all")
    finally:
        shutil.rmtree(work)
    panel = data["panel"]
    trades = lv.with_features(lv.trades_for(panel, data), panel)
    monthly = trades[trades["signal_date"].isin(lv.tradable_signal_days(lv.monthly_signal_days(data["calendar"]), "all"))]
    _, scored, _ = wf.folds(panel, trades, monthly)
    scored = scored.reset_index(drop=True)

    weekly = reprice(scored, data["closes"], {"every": lv.HEDGE_EVERY})
    assert np.allclose(weekly["gross"], scored["gross"]) and np.allclose(weekly["hedge_cost_per_bp"], scored["hedge_cost_per_bp"]), \
        "re-pricing the walk-forward's own hedge must give back its P&L"
    saved = pd.read_parquet(wf.COHORTS).set_index("signal_date")[f"{SCORE}/{BOOK}"]
    again = wf.cohort_returns(scored, wf.weights(scored, SCORE)[BOOK], lv.LEVEL)
    assert len(again) == len(saved) and np.allclose(again.reindex(saved.index), saved), "the rebuilt walk-forward's picks must be the saved ones"
    mark_started(om_dir)                # only now: a crash while loading or rebuilding does not use up the run

    found, primary = {}, {}
    for h_name, hedge in HEDGES.items():
        priced = scored.assign(**reprice(scored, data["closes"], hedge))
        for f_name, share in FILTERS.items():
            name = f"{h_name}/{f_name}"
            books = variant_books(priced, share)
            book = books[(BOOK, lv.LEVEL)]
            primary[name] = book
            gap = (book - books[("buy_all", lv.LEVEL)]).dropna()
            found[name] = {"books": {b: {level: lv.stats(books[(b, level)]) for level in lv.COSTS} for b in wf.BOOKS},
                           "long_top_minus_buy_all": lv.stats(gap),
                           "long_top_by_span": {span: lv.stats(wf.in_years(book, *years)) for span, years in wf.SPANS.items()}}
            print(f"{name}: long top {100 * book.mean():+.2f}% (t {found[name]['books'][BOOK][lv.LEVEL]['t']:.2f})", flush=True)

    claims = {name: lv.one_sided(s, lv.MONTHLY_H) for name, s in primary.items()}
    adjusted = lv.holm_adjust({k: v["p"] for k, v in claims.items()})
    for name, c in claims.items():
        c["p_holm"] = adjusted[name]
        c["outcome"] = "CONFIRMED" if adjusted[name] < ALPHA and c["mean"] > 0 else "NOT CONFIRMED"
    result = {"what": f"Cheaper hedging and tight-spread names for the walk-forward's books ({LABEL}).",
              "run_at": datetime.datetime.now().isoformat(timespec="seconds"), "design": design(),
              "rows": {"monthly_trades": int(len(scored)), "cohorts": int(scored["signal_date"].nunique())},
              "claims": claims, "variants": found, "code": code_hashes()}
    RESULT.write_text(json.dumps(result, indent=2, default=float) + "\n")
    pd.DataFrame(primary).rename_axis("signal_date").reset_index().to_parquet(COHORTS, index=False)
    ledger.record(LEDGER, {"name": "cost study", "hypothesis": "costs", "what": f"12 cost variants of the walk-forward's long book ({LABEL}).",
                           "numbers": {k: {"mean": v["mean"], "t": v["t"], "p_holm": v["p_holm"]} for k, v in claims.items()}})
    print(json.dumps({k: {"mean": round(v["mean"], 4), "t": round(v["t"], 2), "outcome": v["outcome"]} for k, v in claims.items()}, indent=2))
    print(f"Saved {RESULT}")


def main():
    parser = argparse.ArgumentParser(description="V8 step 9: what the walk-forward's books earn when trading costs less")
    sub = parser.add_subparsers(dest="command", required=True)
    reg = sub.add_parser("register")
    reg.add_argument("--force", action="store_true")
    go = sub.add_parser("run")
    go.add_argument("--om-dir", required=True, help="The folder fetch_optionmetrics.py writes")
    args = parser.parse_args()
    register(args.force) if args.command == "register" else run(args.om_dir)


if __name__ == "__main__":
    main()
