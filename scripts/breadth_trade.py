"""
V8, step 6: breadth, then the trade, on 2008 to 2025-04-22 with OptionMetrics.

    OM=<main checkout>/data/optionmetrics
    python scripts/breadth_trade.py breadth --om-dir $OM   # G1 and G2 on the whole universe, as the blind run scores them
    python scripts/breadth_trade.py trade --om-dir $OM     # hedged straddles on the breadth forecasts

The years are not new, so nothing here is a blind test. The headline numbers cover the whole universe,
the 14 names the project was developed on included; the "unseen_names" blocks leave those out (and
Alphabet's class C, the same company as GOOGL). Breadth is the blind run's own evaluate() on 2008-2025. The trade is the V7 straddle study (variance_premium_study,
breakeven_curve) on OptionMetrics' closing quotes: each forecast day, the next day's at-the-money
straddle about 30 days out, hedged daily to expiry, costs from that straddle's own quoted spread.

Fixed before the first run, in this file: the primary book is the cross-section book on the
har_iv+static gap at the medium cost level, judged by its mean cohort P&L (HAC t-test against zero).
Everything else is reported. Every run goes to runs/v8/ledger.json.
"""

import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import presample_run as pr
from breakeven_curve import NOISE_SDS, SEEDS, SHARES, noise_path
from bridge_optionmetrics import CHAIN_READ, recorded_code
from variance_premium_study import COSTS, HAC_LAGS, MAX_STRIKE_GAP, TARGET_DAYS, TOLERANCE_DAYS, run_books
from volregime.data import optionmetrics as om
from volregime.evaluation.stat_tests import diebold_mariano
from volregime.portfolio.breakeven import blended_gap, book_point, break_even, skill_path
from volregime.portfolio.variance_premium import build_trades, cohort_pnl, rank_ic, select_straddles
from volregime.utils import ledger

FIRST, LAST, FIRST_START = pd.Timestamp("2008-01-02"), pd.Timestamp("2025-04-22"), pd.Timestamp("2025-04-23")
BREADTH = ROOT / "runs" / "v8" / "breadth_2008_2025.json"
BREADTH_PREDS = ROOT / "runs" / "v8" / "breadth_predictions.parquet"
TRADE = ROOT / "runs" / "v8" / "trade_2008_2025.json"
TRADES = ROOT / "runs" / "v8" / "trade_trades.parquet"     # *.parquet is git-ignored: it holds OptionMetrics quotes
LABEL = "all universe names (the 14 development names included), seen years: not a blind test"
UNSEEN_LABEL = "unseen names (the 14 development names and Alphabet class C left out), seen years"
FORECASTS = {"har_iv+static": "har_iv+static", "har+static": "har+static", "trailing_rv": "log_rv21", "oracle": "target_rv"}
PRIMARY = ("har_iv+static", "cross_section", "medium")
DISTRIBUTION_GAP = 0.03      # above a quarterly ordinary dividend of almost any stock, below a spin-off or special distribution
ALPHABET_C = 203876          # GOOG, class C: the same company as the current name GOOGL (secid 121812)
_NS = "datetime64[ns]"


def code() -> dict[str, str]:
    return {**recorded_code(), str(Path(__file__).resolve().relative_to(ROOT)): pr.sha256(Path(__file__))}


def current_secids(om_dir: Path) -> set[int]:
    return set(pr.fetch.pick_current(pd.read_parquet(om_dir / "meta" / "secnmd.parquet"))["secid"]) | {ALPHABET_C}


# ── breadth ──

def breadth(args) -> None:
    om_dir = Path(args.om_dir)
    result = pr.evaluate(om_dir, FIRST, LAST, FIRST_START, om_dir)
    preds = result.pop("_preds")
    unseen = preds[~preds["symbol"].isin(current_secids(om_dir))]
    result["reported"]["unseen_names"] = pr.safely(lambda: {"label": UNSEEN_LABEL, "secids": int(unseen["symbol"].nunique()), **pr.compare(unseen)})
    BREADTH.write_text(json.dumps({"what": f"The blind run's scoring on 2008 to 2025-04-22, the whole universe ({LABEL}).",
                                   **result, "code": code()}, indent=2) + "\n")
    preds.to_parquet(BREADTH_PREDS, index=False)
    ledger.record(pr.LEDGER, {"name": "breadth 2008-2025", "hypothesis": "breadth", "what": f"G1 and G2 on the whole universe ({LABEL}).",
                              "numbers": {n: {k: c[k] for k in ("gain", "se", "p_holm", "folds_better", "folds")} for n, c in result["claims"].items()},
                              "verdict": ", ".join(f"{n} {c['outcome']}" for n, c in result["claims"].items())})
    print(f"Saved {BREADTH}")


# ── the trade ──

def adjusted_closes(secprd: pd.DataFrame) -> dict[int, pd.Series]:
    """
    secid -> |close| x cfadj by date. A negative close is a bid/ask midpoint; cfadj puts every day in one unit across splits.

    cfadj does not move for a spin-off or a special distribution, though the option contracts are adjusted for them, so
    the close falls while OptionMetrics' total return does not. Such a day (the two returns differ by more than
    DISTRIBUTION_GAP) gets no close: spot_path then refuses every straddle held across it.
    """
    rows = secprd[secprd["secid"].notna() & secprd["close"].notna() & (secprd["close"] != 0) & (secprd["cfadj"] > 0)]
    rows = rows.assign(secid=rows["secid"].astype("int64"), date=pd.to_datetime(rows["date"]).astype(_NS)).sort_values(["secid", "date"])
    price = (rows["close"].abs() * rows["cfadj"]).astype("float64")
    moved = price.groupby(rows["secid"]).pct_change()
    price = price.mask((rows["return"].astype("float64") - moved).abs() > DISTRIBUTION_GAP)
    series = pd.Series(price.to_numpy(), index=pd.DatetimeIndex(rows["date"]))
    secid = rows["secid"].to_numpy()
    return {int(s): series[secid == s] for s in np.unique(secid)}


def month_straddles(rows: pd.DataFrame, spot: pd.DataFrame) -> pd.DataFrame:
    """One month of option rows (CHAIN_READ) -> select_straddles' straddles, symbol = secid; `spot` is [date, symbol, spot]."""
    days = (pd.to_datetime(rows["exdate"]) - pd.to_datetime(rows["date"])).dt.days
    rows = rows[days.between(TARGET_DAYS - TOLERANCE_DAYS, TARGET_DAYS + TOLERANCE_DAYS + 1)]   # +1: om.chain moves a Saturday expiry to Friday
    chain = om.chain(rows)
    chain = chain.assign(date=chain["date"].astype(_NS), expiration=chain["expiration"].astype(_NS), symbol=chain["act_symbol"].astype("int64"))
    chain = chain.merge(spot.assign(date=spot["date"].astype(_NS)), on=["date", "symbol"])
    return select_straddles(chain, TARGET_DAYS, TOLERANCE_DAYS, MAX_STRIKE_GAP)


def straddles(om_dir: Path, first, last, spot: pd.DataFrame) -> pd.DataFrame:
    """Every straddle of first..last, a month at a time, from the other names' rows and the current names' chains cut the same way."""
    out = []
    for near in om.month_files(om_dir / "chain_near", first, last):
        rows = [pd.read_parquet(near, columns=CHAIN_READ)]
        full = om_dir / "chain_full" / near.name
        if full.exists():                                   # the current names' full chains, cut as the other names' rows were pulled
            full = pd.read_parquet(full, columns=CHAIN_READ)
            days = (pd.to_datetime(full["exdate"]) - pd.to_datetime(full["date"])).dt.days
            rows.append(full[days.between(*pr.PULLED_DTE) & full["delta"].abs().between(*pr.PULLED_ABS_DELTA)])
        out.append(month_straddles(pd.concat(rows, ignore_index=True), spot))
        print(f"  {near.stem}: {len(out[-1])} straddles", flush=True)
    found = pd.concat(out, ignore_index=True)
    return found[(found["date"] >= first) & (found["date"] <= last)].reset_index(drop=True)


def _hac(series: pd.Series) -> dict:
    t_stat, p_value = diebold_mariano(series.to_numpy(), np.zeros(len(series)), h=HAC_LAGS)
    return {"mean": float(series.mean()), "t_stat": float(t_stat), "p_value": float(p_value), "days": int(len(series))}


def trade_study(preds: pd.DataFrame, quotes: pd.DataFrame, closes: dict[int, pd.Series], current: set[int]) -> tuple[dict, pd.DataFrame]:
    """The V7 straddle study on these forecasts: books, rank IC, the break-even band, the unseen names alone, the primary book by year."""
    trades, daily = build_trades(preds[["date", "symbol"]], quotes, closes, hedge_cost_bps=1.0)
    gap = preds[["date", "symbol"]].assign(**{name: preds[col] - preds["log_iv21"] for name, col in FORECASTS.items()})
    gaps = trades[["signal_date", "symbol"]].merge(gap.rename(columns={"date": "signal_date"}), on=["signal_date", "symbol"],
                                                    how="left", validate="one_to_one")
    books, stats, _ = run_books(trades, daily, gaps, forecasts=FORECASTS)

    dates, long_return = trades["signal_date"].to_numpy(), (trades["gross"] / trades["premium"]).to_numpy()
    daily_ic = {name: rank_ic(dates, gaps[name].to_numpy(), long_return) for name in FORECASTS}
    ic = {name: {"mean_rank_ic" if k == "mean" else k: v for k, v in _hac(s).items()} for name, s in daily_ic.items()}
    paired = pd.concat([daily_ic[PRIMARY[0]], daily_ic["har+static"]], axis=1).dropna()

    perfect, base = gaps["oracle"].to_numpy(), gaps[PRIMARY[0]].to_numpy()
    blend = skill_path(trades, {f"blend_{s:g}": blended_gap(base, perfect, s) for s in SHARES}, COSTS)
    noise = noise_path(trades, perfect, NOISE_SDS, SEEDS)
    band = {name: {level: break_even(path["rank_ic"], path[level]) for level in COSTS} for name, path in (("blend", blend), ("noise", noise))}

    unseen = ~trades["symbol"].isin(current).to_numpy()
    unseen_point = {"label": UNSEEN_LABEL, "names": int(trades.loc[unseen, "symbol"].nunique()), "trades": int(unseen.sum()),
                    **book_point(trades[unseen].reset_index(drop=True), base[unseen], COSTS)}

    book, rule, level = PRIMARY
    fraction, bps = COSTS[level]
    weights = books[f"{book}/{rule}"]
    invested = pd.Series(np.abs(weights)).groupby(dates).sum() > 0
    cohort = cohort_pnl(trades.assign(hedge_cost=bps * trades["hedge_cost"]), weights, fraction)
    cohort = cohort[invested.reindex(cohort.index).to_numpy()]
    spread = trades["half_spread"] / trades["premium"]
    report = {
        "label": LABEL,
        "settings": {"forecasts": FORECASTS, "primary": dict(zip(("forecast", "rule", "cost_level"), PRIMARY)), "hac_lags": HAC_LAGS,
                     "target_days": TARGET_DAYS, "tolerance_days": TOLERANCE_DAYS, "max_strike_gap": MAX_STRIKE_GAP,
                     "costs": {k: {"share_of_half_spread": f, "hedge_bps": b} for k, (f, b) in COSTS.items()},
                     "survivors_only": "a trade needs a close on every day to expiry, and a forecast needs its 21-day target: "
                                       "names that stop trading inside the month are not traded",
                     "distribution_gap": DISTRIBUTION_GAP},
        "trades": {"forecasts": int(len(preds)), "trades": int(len(trades)), "names": int(trades["symbol"].nunique()),
                   "days_without_close_for_a_distribution": int(sum(int(c.isna().sum()) for c in closes.values())),
                   "first_signal": str(trades["signal_date"].min().date()), "last_expiry": str(trades["expiry_date"].max().date()),
                   "median_half_spread_pct_of_premium": float(100 * spread.median()), "mean_half_spread_pct_of_premium": float(100 * spread.mean()),
                   "mean_cost_pct_of_premium": {lv: float(100 * (f * spread + b * trades["hedge_cost"] / trades["premium"]).mean())
                                                for lv, (f, b) in COSTS.items()}},
        "primary": {"book": f"{book}/{rule}", "cost_level": level, **stats[f"{book}/{rule}"][level]},
        "books": stats,
        "rank_ic": ic,
        "rank_ic_primary_minus_har": _hac(paired.iloc[:, 0] - paired.iloc[:, 1]),
        "break_even": band,
        "blend": json.loads(blend.to_json(orient="index")),
        "noise": json.loads(noise.to_json(orient="index")),
        "unseen_names": unseen_point,
        "primary_by_year_pct": {str(y): float(v) for y, v in (100 * cohort.groupby(cohort.index.year).mean()).items()},
    }
    out = trades.rename(columns={"hedge_cost": "hedge_cost_per_bp"}).join(gaps[list(FORECASTS)].add_prefix("gap_"))
    return report, out


def trade(args) -> None:
    om_dir = Path(args.om_dir)
    preds = pd.read_parquet(BREADTH_PREDS)
    preds["date"] = preds["date"].astype(_NS)
    secprd = om.read_months(om_dir / "secprd", columns=["secid", "date", "close", "cfadj", "return"], first=FIRST, end=LAST)
    closes = adjusted_closes(secprd)
    priced = secprd[secprd["secid"].notna() & (secprd["close"].abs() > 0)]
    spot = pd.DataFrame({"date": priced["date"].astype(_NS), "symbol": priced["secid"].astype("int64"), "spot": priced["close"].abs()})
    print("Straddles from the option rows ...", flush=True)
    quotes = straddles(om_dir, preds["date"].min(), LAST, spot)
    print(f"{len(quotes):,} straddles; building trades ...", flush=True)
    report, trades = trade_study(preds, quotes, closes, current_secids(om_dir))
    TRADE.write_text(json.dumps({"what": f"Hedged straddles on the breadth forecasts ({LABEL}).",
                                 "run_at": datetime.datetime.now().isoformat(timespec="seconds"), **report, "code": code()}, indent=2) + "\n")
    trades.to_parquet(TRADES, index=False)
    p = report["primary"]
    ledger.record(pr.LEDGER, {"name": "trade 2008-2025", "hypothesis": "trade", "what": f"Straddle books on the breadth forecasts ({LABEL}).",
                              "numbers": {"primary": {k: p[k] for k in ("book", "cost_level", "mean_pct", "t_stat", "p_value")},
                                          "rank_ic": {n: r["mean_rank_ic"] for n, r in report["rank_ic"].items()},
                                          "break_even": report["break_even"]}})
    print(json.dumps({k: report[k] for k in ("trades", "primary", "rank_ic", "break_even", "unseen_names")}, indent=2))
    print(f"Saved {TRADE}")


def main():
    parser = argparse.ArgumentParser(description="V8 step 6: breadth, then the trade, on 2008 to 2025-04-22")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, action in (("breadth", breadth), ("trade", trade)):
        command = commands.add_parser(name)
        command.add_argument("--om-dir", required=True, help="The folder fetch_optionmetrics.py writes")
        command.set_defaults(action=action)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
