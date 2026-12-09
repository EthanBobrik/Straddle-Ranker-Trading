"""
V8: check every number in reports/V8_Research_Report.md against the saved results in runs/v8/.

Each fact is (where it comes from, the text the report must contain): the value from its JSON file,
formatted as the report prints it. A number typed by hand that has drifted from its file fails here.

Usage:
    python scripts/check_v8_report.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "V8_Research_Report.md"
V8 = ROOT / "runs" / "v8"


def _load(name: str) -> dict:
    return json.loads((V8 / name).read_text())


def _minus(text: str) -> str:
    return text.replace("-", "−")


def pct(x: float) -> str:
    """A share of premium as the report prints it: +4.0%, −3.6%."""
    return _minus(format(100 * x, "+.1f")) + "%"


def num(x: float, fmt: str) -> str:
    return _minus(format(x, fmt))


def facts() -> list[tuple[str, str]]:
    out = []
    add = lambda source, text: out.append((source, text))

    bridge = _load("bridge.json")
    add("bridge om_std mean", num(bridge["om_std"]["mean_difference"], "+.4f"))
    add("bridge om_std correlation", num(bridge["om_std"]["correlation"], ".4f"))
    add("bridge om_std name-days", f"{bridge['om_std']['symbol_days']:,}")
    add("bridge om_chain mean", num(bridge["om_chain"]["mean_difference"], ".4f"))
    add("bridge om_chain correlation", num(bridge["om_chain"]["correlation"], ".4f"))

    blind = _load("presample_result.json")
    g1, g2 = blind["claims"]["G1"], blind["claims"]["G2"]
    add("blind G1 row", f"| {g1['gain']:.4f} ({g1['se']:.4f}) | {g1['folds_better']} of {g1['folds']} | < 0.0001 | {g1['outcome']} |")
    add("blind G2 row", f"| {g2['gain']:.4f} ({g2['se']:.4f}) | {g2['folds_better']} of {g2['folds']} | {g2['p_holm']:.3f} | {g2['outcome']} |")
    add("blind G2 halves", f"{num(g2['first_half'], '.4f')} in the first half and {num(g2['second_half'], '.4f')}")
    add("blind rows", f"{blind['rows']['secids_scored']} securities and {blind['rows']['scored']:,} scored rows")
    add("blind folds", f"{len(blind['folds'])} folds from {blind['folds'][0][1]} to {blind['folds'][-1][2]}")
    power = _load("preregistration_presample.json")["power"]["G2"]
    add("blind G2 power", f"({round(100 * power['power_holm_worst'])} to {round(100 * power['power_holm_best'])}%)")
    missing = blind["reported"]["share_without_implied_vol"]
    add("blind missing iv", f"{100 * missing['option_rows']['overall']:.1f}% of member days before 2008, against {100 * missing['om_std']['overall']:.1f}%")

    breadth = _load("breadth_2008_2025.json")
    b1, b2 = breadth["claims"]["G1"], breadth["claims"]["G2"]
    add("breadth G1 row", f"| G1 | {b1['gain']:.4f} | {b1['folds_better']} of {b1['folds']} | {b1['p_holm']:.4f} | {b1['outcome']} |")
    add("breadth G2 row", f"| G2 | {b2['gain']:.4f} | {b2['folds_better']} of {b2['folds']} | {b2['p_holm']:.3f} | {b2['outcome']} |")
    add("breadth G2 without largest", f"G2's gain is {b2['without_largest']:.4f}")
    add("breadth size", f"{len(breadth['folds'])} folds, {breadth['rows']['secids_scored']} securities,\n{breadth['rows']['scored']:,} scored rows")

    trade = _load("trade_2008_2025.json")
    primary = trade["primary"]
    add("trade primary", f"{_minus(format(primary['mean_pct'], '.1f'))}% of premium per day's trades at medium costs (t {num(primary['t_stat'], '.1f')})")
    add("trade rank IC", f"rank IC is {trade['rank_ic']['har_iv+static']['mean_rank_ic']:.3f}")
    add("trade break-even", f"needs {trade['break_even']['blend']['medium']:.2f} ({trade['break_even']['noise']['medium']:.2f} on the noise path)")
    add("trade har IC", f"({trade['rank_ic']['har+static']['mean_rank_ic']:.3f})")
    add("trade size", f"{trade['trades']['trades']:,} straddles on {trade['trades']['names']} names")
    add("trade distribution days", f"({trade['trades']['days_without_close_for_a_distribution']} such days)")
    short = trade["books"]["short_all"]
    add("trade short all", f"{_minus(format(short['none']['mean_pct'], '+.1f'))}% of premium before costs and nothing after the low cost level ({_minus(format(short['low']['mean_pct'], '.1f'))}%)")

    dev = _load("longvol_dev.json")["walk_forward"]
    ic = dev["mean_rank_ic"]
    add("dev rank IC", f"LightGBM ranker {ic['lgb_ranker']:.3f}, ridge {ic['ridge_ranker']:.3f}, historical minus implied {ic['gap252']:.3f}, vol-model gap {ic['vol_gap']:.3f}")
    book, everything = dev["books"]["lgb_ranker/quintile"], dev["books"]["buy_everything"]
    add("dev book", f"{pct(book['mean'])} of premium a month at medium costs (t {book['t']:.1f}); buying everything {pct(everything['mean'])}")
    add("dev difference", f"the\n  difference {pct(book['minus_everything']['mean'])} (t {book['minus_everything']['t']:.1f})")
    add("dev qlike", f"QLIKE of {num(dev['mean_qlike']['lgb'], '.3f')} against {num(dev['mean_qlike']['har_iv'], '.3f')}")
    add("dev cohorts", f"{book['n']} monthly cohorts")

    reg = _load("registration_longvol.json")["power"]
    loose, strict = reg["detectable_mean"]["alpha_0.0500"], reg["detectable_mean"]["alpha_0.0167"]
    add("registration power", f"about {100 * loose['T2']:.1f}% for T2 and {100 * loose['T1']:.1f}%\nfor T1 (at a 5% level; {100 * strict['T2']:.1f}% and {100 * strict['T1']:.1f}% at 5%/3)")
    add("registration cohorts", f"With {reg['test_cohorts']} test cohorts")

    test, confirm = _load("longvol_test.json"), _load("longvol_confirm.json")
    add("cohorts row", f"| Monthly cohorts | {test['cohorts']} | {confirm['cohorts']} |")
    add("trades row", f"| Straddles traded | {test['trades']:,} | {confirm['trades']:,} |")
    t_all, c_all = test["reported"]["books"]["buy_everything"], confirm["reported"]["books"]["buy_everything"]
    add("everything row", f"| Buy every straddle, per month | {pct(t_all['mean'])} | {pct(c_all['mean'])} |")
    t_book, c_book = test["reported"]["books"]["lgb_ranker/quintile"], confirm["reported"]["books"]["lgb_ranker/quintile"]
    add("book row", f"| The book, per month | {pct(t_book['mean'])} | {pct(c_book['mean'])} |")
    row = lambda c: f"{pct(c['mean'])} (t {num(c['t'], '.1f')}), {c['outcome']}"
    bold = lambda c: f"**{row(c)}**"
    add("T2 row", f"| **T2: book minus buying everything** | {bold(test['claims']['T2'])} | {bold(confirm['claims']['T2'])} |")
    add("T1 row", f"| T1: book above zero | {row(test['claims']['T1'])} | {row(confirm['claims']['T1'])} |")
    f1 = lambda c: f"{num(c['mean'], '.4f')} (t {num(c['t'], '.1f')}), {c['outcome']}"
    add("F1 row", f"| F1: QLIKE gain of the vol model | {f1(test['claims']['F1'])} | {f1(confirm['claims']['F1'])} |")
    add("summary T2", f"{pct(test['claims']['T2']['mean'])} of premium a\n  month on 2017-2025 (t {test['claims']['T2']['t']:.1f}) and {pct(confirm['claims']['T2']['mean'])} on 1996-2007 (t {confirm['claims']['T2']['t']:.1f})")
    add("summary T1", f"book itself earns {pct(test['claims']['T1']['mean'])} and {pct(confirm['claims']['T1']['mean'])} a month")

    tr, cr = test["reported"], confirm["reported"]
    add("costs none", f"Before costs the book earns {pct(tr['costs']['none']['book']['mean'])} a month on 2017-2025 and {pct(cr['costs']['none']['book']['mean'])} on 1996-2007")
    add("costs low", f"low cost level {pct(tr['costs']['low']['book']['mean'])} and {pct(cr['costs']['low']['book']['mean'])}")
    detail = tr["book_detail"]
    add("cost split", f"Its spread costs {detail['spread_cost_pct']:.1f}% of premium and its hedge {detail['hedge_cost_pct']:.1f}%")
    add("gap252", f"only on 1996-2007 ({pct(cr['books']['gap252/quintile']['minus_everything']['mean'])}), not on 2017-2025 ({pct(tr['books']['gap252/quintile']['minus_everything']['mean'])})")
    add("ridge", f"by {pct(tr['books']['ridge_ranker/quintile']['minus_everything']['mean'])} and {pct(cr['books']['ridge_ranker/quintile']['minus_everything']['mean'])}")
    add("daily hedge", f"loses {pct(tr['daily_hedge']['book']['mean'])} a month on 2017-2025 and buying\n  everything {pct(tr['daily_hedge']['buy_everything']['mean'])}")
    feb = tr["without_feb_2020_cohort"]["minus_everything"]
    add("without feb 2020", f"is {pct(feb['mean'])} (t {feb['t']:.1f})")
    halves = cr["halves"]
    add("halves", f"1996-2001 ({pct(halves['1996_2001']['book']['mean'])} a month)")
    add("halves 2", f"lost {pct(halves['2002_2007']['book']['mean'])} a month while still beating buying everything by {pct(halves['2002_2007']['minus_everything']['mean'])}")
    add("beta", f"buying every straddle is {tr['beta_to_buying_everything']:.2f}")
    add("coverage test", f"{tr['signals']['no_straddle_or_path']:,} of {tr['signals']['member_rows_on_signal_days']:,} member signals")
    add("coverage confirm", f"{cr['signals']['no_straddle_or_path']:,} of {cr['signals']['member_rows_on_signal_days']:,},")
    years = tr["by_year"]
    below = [y for y, v in years["book"].items() if v < 0]
    add("years below zero", "below zero in " + ", ".join(below[:-1]) + f" and {below[-1]}")
    if all(years["book"][y] > years["buy_everything"][y] for y in years["book"]):
        add("every year above", "above buying everything\n  in every year")
    text = walkforward_text()
    for key, value in text.items():
        if key == "rows":
            for line in value.split("\n"):
                add("walk-forward table", line)
        elif key == "choices":
            add("walk-forward choices", "in every year\nbut " + value.replace(", ", " and "))
        elif key == "cohorts":
            add("walk-forward size", value)
        elif key == "ic_min":
            add("walk-forward lowest IC", f"(lowest {value} in 2001)")
        else:
            add(f"walk-forward {key}", value)
    for key, value in {**cost_text(), **explore_text(), **dispersion_text(), **earnings_text()}.items():
        for line in value.split("\n"):
            add(key, line)
    return out


HEDGE_LABELS = [("daily", "Every close"), ("weekly", "Every 5 closes (weekly)"), ("every_10", "Every 10 closes"),
                ("every_21", "Every 21 closes"), ("band_0.10", "Band 0.10"), ("band_0.20", "Band 0.20")]


def cost_text() -> dict[str, str]:
    """Section 6.8's numbers (runs/v8/cost_study.json), formatted as the report prints them."""
    cs = _load("cost_study.json")
    v, claims = cs["variants"], cs["claims"]
    with_t = lambda s: f"{pct(s['mean'])} (t {num(s['t'], '.1f')})"
    rows = [f"| {label} | {pct(v[h + '/all']['books']['long_top']['none']['mean'])} | {with_t(v[h + '/all']['books']['long_top']['medium'])} | "
            f"{with_t(v[h + '/tight_half']['books']['long_top']['medium'])} | {pct(v[h + '/all']['books']['long_top']['medium']['sd'])[1:]} |"
            for h, label in HEDGE_LABELS]
    gaps = [v[k]["long_top_minus_buy_all"] for k in v]
    worst21 = v["every_21/tight_half"]["books"]["long_top"]["medium"]["worst"]
    return {"cost rows": "\n".join(rows),
            "cost confirmed": f"{sum(c['outcome'] == 'CONFIRMED' for c in claims.values())} of {len(claims)} variants",
            "cost gap range": f"{pct(min(g['mean'] for g in gaps))} to {pct(max(g['mean'] for g in gaps))} a month "
                              f"(t {min(g['t'] for g in gaps):.1f} to {max(g['t'] for g in gaps):.1f})",
            "cost worst 21": f"worst cohort {pct(worst21)}"}


def explore_text() -> dict[str, str]:
    """Section 6.9's numbers (runs/v8/explore.json), formatted as the report prints them."""
    ex = _load("explore.json")
    tests, books = ex["family"]["tests"], {k: b for t in ex["tenors"].values() for k, b in t["books"].items()}
    med = lambda k: books[k]["levels"]["medium"]
    cell = lambda k: f"{pct(med(k)['mean'])} (t {num(med(k)['t'], '.1f')})"
    out = {}
    for d, t in ex["tenors"].items():
        for m in ("lgb", "window", "raw"):
            ics = [f[f"ic_{m}"][str(f["trees"][m])] for f in t["folds"]]
            out[f"explore ic {d} {m}"] = f"{sum(ics) / len(ics):.3f} ({sum(i > 0 for i in ics)} of {len(ics)} years)"
    rows = [("Top tenth", "lgb/all/top10"), ("Top fifth", "lgb/all/top20"), ("Top third", "lgb/all/top33"),
            ("Top fifth, tight half", "lgb/tight_half/top20"), ("Predicted to make money, tight half", "raw/tight_half/threshold"),
            ("Sell the bottom fifth, tight half", "lgb/tight_half/short20"), ("Long-short, tight half", "lgb/tight_half/ls50"),
            ("Buy every straddle", "lgb/all/buy_all")]
    out["explore rows"] = "\n".join(
        f"| {label} | {cell('30d/' + k)} | {pct(med('30d/' + k)['sd'])[1:]} | {cell('60d/' + k)} | {pct(med('60d/' + k)['sd'])[1:]} |" for label, k in rows)
    cost = lambda k: books[k]["levels"]["none"]["mean"] - med(k)["mean"]
    best = max(tests, key=lambda k: tests[k]["t"])
    out.update({
        "explore cost 30": f"{pct(cost('30d/lgb/all/top20'))[1:]} of premium a month at 30 days",
        "explore cost 60": f"{pct(cost('60d/lgb/all/top20'))[1:]} at 60 days",
        "explore gross 60": f"before costs {pct(books['60d/lgb/all/top20']['levels']['none']['mean'])} a month",
        "explore buy_all none 60": f"buying every 60-day straddle earns {pct(books['60d/lgb/all/buy_all']['levels']['none']['mean'])}",
        "explore count": f"{ex['family']['count']} books, {len(ex['family']['cleared'])} cleared",
        "all books": f"none of the\n  {ex['family']['count'] + len(_load('cost_study.json')['claims'])} books earns",
        "explore best": f"t {num(tests[best]['t'], '.2f')}, Holm p {tests[best]['p_holm']:.2f}",
        "explore best worst": f"worst cohort {pct(med(best)['worst'])}",
        "explore break-even": f"{books['30d/lgb/tight_half/top20']['break_even']['7bps']:.2f} times the quoted half-spread",
    })
    return out


ROW_LABELS = [("buy_all", "Buy every straddle"), ("long_top", "Long the top fifth"), ("sell_all", "Sell every straddle"),
              ("short_bottom", "Sell the bottom fifth"), ("long_short", "Long-short (half each)"),
              ("long_top_minus_buy_all", "Top fifth minus buying everything"),
              ("short_bottom_minus_sell_all", "Bottom fifth sold minus selling everything")]


def walkforward_text() -> dict[str, str]:
    """The walk-forward section's numbers, formatted as the report prints them (also used to fill it in)."""
    wf = _load("longvol_walkforward.json")
    books = wf["books"]["lgb_ranker"]
    cell = lambda v, with_t: f"{pct(v['mean'])} (t {num(v['t'], '.1f')})" if with_t else pct(v["mean"])
    rows = [f"| {label} | " + " | ".join(cell(v, book.endswith(("minus_buy_all", "minus_sell_all")) or span == "1998-2025")
                                         for span, v in books[book].items()) + " |" for book, label in ROW_LABELS]
    folds = wf["folds"]
    chosen_ic = [f["rank_ic"][str(f["rank_trees"])] for f in folds]
    years = wf["by_year"]["lgb_ranker"]
    costs = wf["costs"]["lgb_ranker"]
    worst = wf["worst_cohorts"]["short_bottom"]
    return {"rows": "\n".join(rows),
            "ic_min": f"{min(chosen_ic):.3f}" if all(v > 0 for v in chosen_ic) else "NOT ALL POSITIVE",
            "gap_negative": str(sum(f["rank_ic_gap252"] < 0 for f in folds)),
            "years_above": str(sum(years["long_top"][y] > years["buy_all"][y] for y in years["long_top"])),
            "lt_none": pct(costs["long_top"]["none"]["mean"]), "sb_none": pct(costs["short_bottom"]["none"]["mean"]),
            "ls_none": pct(costs["long_short"]["none"]["mean"]), "lt_low": pct(costs["long_top"]["low"]["mean"]),
            "sb_low": pct(costs["short_bottom"]["low"]["mean"]), "ls_low": pct(costs["long_short"]["low"]["mean"]),
            "ba_none": pct(costs["buy_all"]["none"]["mean"]), "sa_none": pct(costs["sell_all"]["none"]["mean"]),
            "sb_worst": pct(worst["2011-07-15"]).lstrip("−+"),
            "sb_no_crash": pct(wf["without_crash_cohorts"]["short_bottom"]["mean"]),
            "vol_gain": num(wf["vol_model_qlike_gain"]["1998-2025"]["mean"], ".4f"),
            "vol_t": num(wf["vol_model_qlike_gain"]["1998-2025"]["t"], ".1f"),
            "wf_long": pct(books["long_top_minus_buy_all"]["1998-2025"]["mean"]),
            "wf_long_t": f"{books['long_top_minus_buy_all']['1998-2025']['t']:.1f}",
            "wf_short": pct(books["short_bottom_minus_sell_all"]["1998-2025"]["mean"]),
            "wf_short_t": f"{books['short_bottom_minus_sell_all']['1998-2025']['t']:.1f}",
            "choices": ", ".join(str(f["year"]) for f in folds if f["sequential_score"] != "lgb_ranker"),
            "cohorts": f"{wf['rows']['cohorts']} monthly cohorts, {wf['rows']['names']:,} names"}


DISPERSION_ROWS = [("Top fifth, no hedge", "equal/none"), ("Top fifth, SPY beta hedge", "equal/beta"),
                   ("Top fifth, SPY vega hedge", "equal/vega"), ("Top fifth sized by risk, SPY vega hedge", "risk/vega"),
                   ("Every straddle, SPY vega hedge (no ranking)", "everything/vega")]


def dispersion_text() -> dict[str, str]:
    """Section 6.10's numbers (runs/v8/dispersion.json), formatted as the report prints them."""
    d = _load("dispersion.json")
    b = d["books"]
    med = lambda k: b[k]["levels_2008_2025"]["medium"]
    cell = lambda k: f"{pct(med(k)['mean'])} (t {num(med(k)['t'], '.2f')})"
    rows = [f"| {label} | {cell(k + '/all')} | {cell(k + '/tight_half')} | {pct(med(k + '/tight_half')['sd'])[1:]} |" for label, k in DISPERSION_ROWS]
    best, gap = b["equal/vega/tight_half"], b["equal/vega/all"]["minus_everything"]
    periods = best["medium_by_period"]
    spy = d["spy_short_alone_2008_2025"]["medium"]
    return {"dispersion rows": "\n".join(rows),
            "dispersion cohorts": f"{d['rows']['spy_cohorts']} monthly cohorts from 2008",
            "dispersion vega ratio": f"about {b['equal/vega/all']['hedge_ratio']['mean']:.2f} SPY straddles per unit",
            "dispersion gap": f"by {pct(gap['mean'])} a month (t {num(gap['t'], '.1f')})",
            "dispersion periods": f"{pct(periods['2008-2012']['mean'])} a month in 2008-2012, {pct(periods['2013-2017']['mean'])} in 2013-2017 and "
                                  f"{pct(periods['2018-2025']['mean'])} in 2018-2025",
            "dispersion worst": f"worst cohort, January 2018, lost {pct(best['levels_2008_2025']['medium']['worst'])[1:]}",
            "dispersion sd": f"from {pct(med('equal/none/all')['sd'])[1:]} to {pct(med('equal/vega/all')['sd'])[1:]}",
            "dispersion spy alone": f"{pct(spy['mean'])} a month (t {num(spy['t'], '.1f')}, worst cohort {pct(spy['worst'])})",
            "dispersion books": f"{len(b)} books"}


def earnings_text() -> dict[str, str]:
    """Section 6.11's numbers (runs/v8/earnings.json), formatted as the report prints them."""
    e = _load("earnings.json")
    dg, ic, books = e["diagnostics"], e["rank_ic"], e["books"]
    cell = lambda k: f"{pct(books[k]['medium']['mean'])} (t {num(books[k]['medium']['t'], '.1f')})"
    rows = [f"| {label} | {ic[m]['mean']:.3f} | {cell(m + '/all/top20')} | {cell(m + '/tight_half/top20')} |"
            for label, m in (("Without earnings dates", "base"), ("With projected dates (known in advance)", "projected"),
                             ("With actual dates (look-ahead upper bound)", "actual"))]
    within = dg["projected_within_sessions"]
    life = dg["mean_by_actual_life"]
    return {"earnings rows": "\n".join(rows),
            "earnings size": f"{e['rows']['announcements']:,} announcements of {e['rows']['secids']:,} names",
            "earnings coverage": f"{pct(dg['covered_share'])[1:]} of the monthly straddles",
            "earnings within": f"within 3 trading days {pct(within['3'])[1:]} of the time and within 7 days {pct(within['7'])[1:]}",
            "earnings match": f"agrees with the actual one {pct(dg['projected_life_matches_actual'])[1:]} of the time",
            "earnings life": f"{pct(life['1']['gross'])} of premium before costs and {pct(life['1']['net_medium'])} after medium costs, against "
                             f"{pct(life['0']['gross'])} and {pct(life['0']['net_medium'])}",
            "earnings ic gain": f"(t {num(e['ic_gain_over_base']['projected']['t'], '.1f')})",
            "earnings ic actual": f"{ic['actual']['mean']:.3f} (t {num(e['ic_gain_over_base']['actual']['t'], '.1f')})",
            "earnings books": f"{len(books)} books"}

def main() -> int:
    report = REPORT.read_text()
    missing = [(source, text) for source, text in facts() if text not in report]
    for source, text in missing:
        print(f"MISSING  {source}: {text!r}")
    print(f"{len(facts()) - len(missing)} of {len(facts())} numbers found in {REPORT.name}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
