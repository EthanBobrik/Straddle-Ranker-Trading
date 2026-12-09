"""
V8, step 5: the blind test on 1996-2007, as runs/v8/preregistration_presample.json registers it.

    OM=<main checkout>/data/optionmetrics
    python scripts/presample_run.py rehearse --om-dir $OM    # the whole run on 2008-2017, seen years
    python scripts/bridge_optionmetrics.py --om-dir $OM      # the bridge again, with the code as it will be frozen
    python scripts/presample_run.py freeze --om-dir $OM      # hashes into runs/v8/presample_freeze.json and the ledger
    (fetch_optionmetrics.py fetch --first-year 1996 --last-year 2007, in the WRDS environment)
    python scripts/presample_run.py run --om-dir $OM         # once

The run reads only <om-dir>/presample/ (prices, returns and OptionMetrics' 30-day implied vol of
1996-01 to 2008-02, the option rows of 1996-2007), plus the universe and the name table. It
refuses to start unless the registration and the freeze are the ones in the ledger, no frozen
file has changed, the bridge recorded in the freeze passed, and the universe, the name table and
the package versions are the frozen ones, and every month file of the blind pull and its manifest
are on disk (listed, not opened). Before it opens any blind-sample file it creates
<om-dir>/presample_run_started and writes "presample run started" to the ledger; once either exists
the run never starts again. G1 and G2 go to the ledger as soon as they are scored; a reported step
that fails leaves its error in the result, and any other failure is recorded as the result.

The freeze accepts the rehearsal and the bridge only if each was made with the code as it is (each
records the hashes of the files it ran), and after the blind pull only with --fix-note.

Deciding (the registration's "test"): G1 and G2 on member rows with OptionMetrics' own 30-day
implied vol, folds from earlier_windows, the cosine test of the fold gains, Holm over the two.
Reported only: per-fold gains, the panel Diebold-Mariano statistic, the 14 current names alone,
the same comparison with the project's own implied vol from the option rows, the share of member
days without an implied vol, and the rows without a target.
"""

import argparse
import datetime
import hashlib
import json
import math
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bridge_optionmetrics import CHAIN_READ, FROZEN_FILES, fetch_module, recorded_code
from probe_horizons import complete_rows
from probe_improvements import earlier_windows, walk_forward
from volregime.data import optionmetrics as om
from volregime.data.linear_panel import EXPIRY_BANDS, EXPIRY_WINDOW, implied_vol, one_expiry_per_band, symbol_panel, thin
from volregime.evaluation.power import triple_outcomes
from volregime.evaluation.second_holdout import MODELS, STATIC
from volregime.evaluation.stat_tests import per_sample_qlike
from volregime.evaluation.verdict import fold_gains, presample_verdicts
from volregime.utils import ledger
from volregime.utils.config import load_config

fetch = fetch_module()
REGISTRATION = fetch.REGISTRATION
LEDGER = ROOT / "runs" / "v8" / "ledger.json"
FREEZE = ROOT / "runs" / "v8" / "presample_freeze.json"
RESULT = ROOT / "runs" / "v8" / "presample_result.json"
PREDICTIONS = ROOT / "runs" / "v8" / "presample_predictions.parquet"
REHEARSAL = ROOT / "runs" / "v8" / "rehearsal_2008_2017.json"
BRIDGE = ROOT / "runs" / "v8" / "bridge.json"
STARTED, CLAIMS_SCORED, FAILED, DONE = "presample run started", "presample claims", "presample run failed", "presample run"
MARKER = "presample_run_started"                # beside the data: one start, whichever checkout or ledger asks

HORIZON, TEST_SIZE, MIN_TRAIN_DAYS = 21, 63, 504
BLIND = (pd.Timestamp("1996-01-02"), pd.Timestamp("2007-12-31"), pd.Timestamp("2008-01-02"))     # first row, last row, first_start
SEEN = (pd.Timestamp("2008-01-02"), pd.Timestamp("2017-12-31"), pd.Timestamp("2018-01-02"))
TARGET_DAYS = pd.Timedelta(days=60)            # calendar days of returns after the last row: its 21-day target
PULLED_DTE, PULLED_ABS_DELTA = (13, 67), (0.30, 0.70)                        # the registered cut of the option rows
PRICE_BUCKETS = ([0, 5, 10, 20, 50, 100, np.inf], ["under 5", "5 to 10", "10 to 20", "20 to 50", "50 to 100", "100 and over"])
CLAIMS = {name: (c["candidate"], c["reference"]) for name, c in json.loads(REGISTRATION.read_text())["claims"].items()}
PACKAGES = {"numpy": "numpy", "pandas": "pandas", "pyarrow": "pyarrow", "scipy": "scipy", "sklearn": "scikit-learn", "statsmodels": "statsmodels"}
MANIFEST = "manifest_1996_2007.json"            # written by the fetch only once every month is on disk
INPUTS = ["universe.parquet", "meta/secnmd.parquet"]


def blind_files() -> list[str]:
    """Every file the blind pull writes, under <om-dir>/presample/: prices and 30-day vols to 2008-02 (the last targets), the rest to 2007-12."""
    months = lambda last: [str(m) for m in pd.period_range("1996-01", last, freq="M")]
    return [f"{sub}/{m}" for sub in ("secprd", "stdopd") for m in months("2008-02")] + \
           [f"{sub}/{m}" for sub in ("vsurfd", "chain_full", "chain_near") for m in months("2007-12")]


# ── the panel ──

def members_only(table: pd.DataFrame, universe: pd.DataFrame, first, last) -> pd.DataFrame:
    """The rows of `table` [date, symbol, ...] dated first..last whose secid is in the universe of that date's year."""
    table = table[(table["date"] >= first) & (table["date"] <= last)]
    key = universe[["secid", "year"]].astype("int64").rename(columns={"secid": "symbol"})
    out = table.assign(year=table["date"].dt.year).merge(key, on=["symbol", "year"]).drop(columns="year")
    return out.sort_values(["date", "symbol"]).reset_index(drop=True)


def member_panel(returns: pd.DataFrame, iv: pd.DataFrame, universe: pd.DataFrame, first, last) -> pd.DataFrame:
    """
    HAR terms, implied vol and target of every member, on the days it is a member.

    HAR terms and targets come from each secid's whole return series (linear_panel.symbol_panel);
    membership and the window only filter rows, as the registration says.
    """
    secids = set(universe.loc[universe["year"].between(first.year, last.year), "secid"].astype("int64"))
    iv_of = {s: part.set_index("date")["log_iv21"] for s, part in iv.groupby("symbol")}
    empty = pd.Series(dtype="float64")
    parts = [symbol_panel(part.set_index("date")["log_return"], iv_of.get(s, empty), HORIZON).assign(symbol=s)
             for s, part in returns[returns["symbol"].isin(secids)].groupby("symbol")]
    return members_only(pd.concat(parts, ignore_index=True), universe, first, last)


def missing_targets(panel: pd.DataFrame, returns: pd.DataFrame) -> dict:
    """Member rows with inputs but no target: those of a security whose prices stop inside the target window, and the rest."""
    last, end = returns.groupby("symbol")["date"].max(), returns["date"].max()
    gone = panel.loc[panel["target_rv"].isna(), "symbol"].map(last) < end
    return {"security_stopped_trading": int(gone.sum()), "end_of_the_data": int((~gone).sum())}


def missing_iv(prices: pd.DataFrame, ivs: dict[str, pd.DataFrame], universe: pd.DataFrame, first, last) -> dict:
    """Per implied vol: the share of member secid-days with a price that have no log_iv21, overall, by year and by price."""
    base = members_only(prices.rename(columns={"secid": "symbol"}).assign(symbol=lambda t: t["symbol"].astype("int64")), universe, first, last)
    bucket = pd.cut(base["close"].abs(), PRICE_BUCKETS[0], right=False, labels=PRICE_BUCKETS[1])
    out = {}
    for name, iv in ivs.items():
        has = base[["date", "symbol"]].merge(iv[["date", "symbol"]].drop_duplicates().assign(has=True), how="left")["has"]
        missing = has.isna().to_numpy()
        out[name] = {"secid_days": int(len(base)), "overall": float(missing.mean()),
                     "by_year": {str(y): float(v) for y, v in pd.Series(missing).groupby(base["date"].dt.year.to_numpy()).mean().items()},
                     "by_price": {str(b): float(v) for b, v in pd.Series(missing).groupby(bucket.to_numpy()).mean().items()}}
    return out


def chain_iv(folder: Path, universe: pd.DataFrame, first, last, filters: dict) -> pd.DataFrame:
    """
    [date, symbol, log_iv21] by the project's own function (linear_panel.build_panel's steps: one expiry per band,
    then implied_vol, no exclude) from the option rows, cut to the registered 13-67 days and |delta| 0.30-0.70.
    Read a month at a time; the current names' full chains do not fit in memory at once.
    """
    members = universe[["secid", "year"]].astype("int64")
    pieces = []
    for sub in ("chain_near", "chain_full"):
        for path in om.month_files(folder / sub, first, last):
            rows = pd.read_parquet(path, columns=CHAIN_READ)
            day, expiry = pd.to_datetime(rows["date"]), pd.to_datetime(rows["exdate"])
            rows = rows[(expiry - day).dt.days.between(*PULLED_DTE) & rows["delta"].abs().between(*PULLED_ABS_DELTA)
                        & (day >= first) & (day <= last)]
            rows = rows.assign(year=pd.to_datetime(rows["date"]).dt.year, secid=rows["secid"].astype("int64")).merge(members, on=["secid", "year"])
            rows = om.chain(rows.drop(columns="year"))
            pieces.extend(one_expiry_per_band(thin(part, *EXPIRY_WINDOW), EXPIRY_BANDS) for _, part in rows.groupby("act_symbol"))
    chains = pd.concat(pieces, ignore_index=True)
    out = [implied_vol(part, filters).rename_axis("date").reset_index().assign(symbol=int(s)) for s, part in chains.groupby("act_symbol")]
    return pd.concat(out, ignore_index=True)[["date", "symbol", "log_iv21"]]


# ── scoring ──

def losses(preds: pd.DataFrame, candidate: str, reference: str):
    truth = preds["target_rv"].to_numpy()
    return per_sample_qlike(preds[candidate].to_numpy(), truth), per_sample_qlike(preds[reference].to_numpy(), truth)


def gains_by_claim(preds: pd.DataFrame) -> dict[str, pd.Series]:
    return {name: fold_gains(*losses(preds, c, r), preds["date"].to_numpy(), preds["fold"].to_numpy()) for name, (c, r) in CLAIMS.items()}


def compare(preds: pd.DataFrame) -> dict:
    """Reported, not deciding: the cosine test with Holm, the fold gains and the panel Diebold-Mariano statistic, per claim."""
    out = {}
    try:
        verdicts = presample_verdicts(gains_by_claim(preds))
    except (ValueError, KeyError) as error:
        verdicts = {name: {"error": str(error)} for name in CLAIMS}
    for name, (c, r) in CLAIMS.items():
        row = {"rows": int(len(preds)), **verdicts[name]}
        try:
            loss_c, loss_r = losses(preds, c, r)
            gains = fold_gains(loss_c, loss_r, preds["date"].to_numpy(), preds["fold"].to_numpy())
            days = int(preds["date"].nunique())
            row["per_fold"] = {str(int(f)): float(g) for f, g in gains.items()}
            row["dm"] = {}
            for label, lags in (("lags_20", 20), ("lags_1.3_sqrt_days", round(1.3 * math.sqrt(days)))):
                run = triple_outcomes(loss_c, loss_r, preds["date"].to_numpy(), preds["fold"].to_numpy(), size=len(gains), lags=lags).iloc[0]
                row["dm"][label] = {"lags": int(lags), "dm_stat": float(run["dm_stat"]), "critical_value": float(run["critical_value"])}
        except (ValueError, KeyError, IndexError) as error:
            row.setdefault("error", str(error))
        out[name] = row
    return out


def score(rows: pd.DataFrame, first_start) -> dict:
    """The registered folds, forecasts and verdicts on the complete rows; raises if the windows are not as registered."""
    dates = np.unique(rows["date"].to_numpy())
    windows = earlier_windows(dates, first_start, TEST_SIZE, HORIZON, MIN_TRAIN_DAYS)
    if not windows or windows[-1][2] != pd.Timestamp(dates[-1]):
        raise ValueError(f"The last window does not end on the last complete day {pd.Timestamp(dates[-1]).date()}.")
    preds = walk_forward(rows, windows, HORIZON, feature_sets=MODELS, static_bases=STATIC)
    done = set(preds["fold"].unique())
    return {"windows": windows, "preds": preds,
            "skipped_windows": [[f, str(s.date()), str(e.date())] for f, s, e in windows if f not in done],
            "claims": presample_verdicts(gains_by_claim(preds))}


def safely(step) -> dict:
    """A reported step's result, or its error: a reported number never takes the deciding one down with it."""
    try:
        return step()
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}


def evaluate(folder: Path, first, last, first_start, om_dir: Path, on_scored=None) -> dict:
    """Everything the registration asks for, on the files in `folder` (presample/ for the run, the 2008+ folder for the rehearsal)."""
    universe = pd.read_parquet(om_dir / "universe.parquet")
    secprd = om.read_months(folder / "secprd", columns=["secid", "date", "close", "return"], first=first, end=last + TARGET_DAYS)
    returns = om.returns(secprd)
    std = om.log_iv21(om.read_months(folder / "stdopd", columns=["secid", "date", "days", "impl_volatility"], first=first, end=last,
                                     filters=[("days", "=", 30)]))
    panel = member_panel(returns, std, universe, first, last)
    rows = complete_rows(panel, MODELS).reset_index(drop=True)
    print(f"{len(panel)} member rows, {len(rows)} complete, {rows['symbol'].nunique()} secids", flush=True)
    scored = score(rows, first_start)
    preds = scored["preds"]
    if on_scored:
        on_scored(scored["claims"], preds)
    for name, row in scored["claims"].items():
        print(f"{name}: gain {row['gain']:+.4f} (se {row['se']:.4f}), p {row['p']:.4f}, Holm {row['p_holm']:.4f}, "
              f"{row['folds_better']}/{row['folds']} folds -> {row['outcome']}", flush=True)

    prices = secprd.loc[secprd["date"] <= last, ["secid", "date", "close"]]
    print("Reported comparisons and the implied vol from the option rows ...", flush=True)

    def current_names():
        current = set(fetch.pick_current(pd.read_parquet(om_dir / "meta" / "secnmd.parquet"))["secid"])
        return {"secids": sorted(int(s) for s in current & set(preds["symbol"])), **compare(preds[preds["symbol"].isin(current)])}

    via_chain = safely(lambda: {"iv": chain_iv(folder, universe, first, last, load_config()["data"]["filters"])})

    def from_option_rows():
        if "error" in via_chain:
            return via_chain
        chain_rows = complete_rows(member_panel(returns, via_chain["iv"], universe, first, last), MODELS).reset_index(drop=True)
        return {"complete_rows": int(len(chain_rows)),
                **compare(walk_forward(chain_rows, scored["windows"], HORIZON, feature_sets=MODELS, static_bases=STATIC))}

    ivs = {"om_std": std, **({} if "error" in via_chain else {"option_rows": via_chain["iv"]})}
    return {
        "rows_dated": [str(first.date()), str(last.date())], "first_test_start": str(first_start.date()),
        "universe": {"years": [first.year, last.year], "secids": int(universe.loc[universe["year"].between(first.year, last.year), "secid"].nunique())},
        "rows": {"member_rows_with_inputs": int(len(panel)), "complete": int(len(rows)), "scored": int(len(preds)),
                 "secids_scored": int(preds["symbol"].nunique())},
        "rows_without_target": safely(lambda: missing_targets(panel, returns)),
        "folds": [[int(f), str(s.date()), str(e.date())] for f, s, e in scored["windows"]],
        "skipped_windows": scored["skipped_windows"],
        "claims": scored["claims"],
        "reported": {"all_members": safely(lambda: compare(preds)),
                     "current_names": safely(current_names),
                     "implied_vol_from_option_rows": safely(from_option_rows),
                     "share_without_implied_vol": safely(lambda: missing_iv(prices, ivs, universe, first, last))},
        "_preds": preds,
    }


# ── the locks ──

def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def versions() -> dict[str, str]:
    return {"python": platform.python_version(), **{name: version(package) for name, package in PACKAGES.items()}}


def input_hashes(om_dir: Path) -> dict[str, str]:
    return {name: sha256(om_dir / name) for name in INPUTS}


def code_files() -> list[str]:
    """This script, every project module loaded with it, the configs, the registration and the fetch script, under the project folder."""
    return sorted(set(recorded_code()) | {str(Path(__file__).resolve().relative_to(ROOT))})


def started(om_dir: Path | None = None) -> bool:
    return any(entry.get("name") == STARTED for entry in ledger.read(LEDGER)) or bool(om_dir and (om_dir / MARKER).exists())


def other_code(recorded: dict[str, str]) -> list[str]:
    """The files whose content now differs from the hashes a report recorded it was made with."""
    return [name for name, digest in recorded.items() if not (ROOT / name).exists() or sha256(ROOT / name) != digest]


def check_before_freeze(om_dir: Path, fix_note: str | None) -> dict:
    if not fetch.registered():
        raise SystemExit("The registration is not the one hashed in the ledger. Nothing was frozen.")
    if started(om_dir):
        raise SystemExit("The blind run has already been started; the freeze cannot be rewritten.")
    if not REHEARSAL.exists():
        raise SystemExit(f"Rehearse first ({REHEARSAL.name} is missing). Nothing was frozen.")
    bridge = json.loads(BRIDGE.read_text())
    if not bridge["om_std"]["gate_passes"]:
        raise SystemExit("The bridge fails the registered gate: the run is not done. Nothing was frozen.")
    for name, report in (("bridge", bridge), ("rehearsal", json.loads(REHEARSAL.read_text()))):
        changed = other_code(report.get("code", {"(no code hashes recorded)": ""}))
        if changed:
            raise SystemExit(f"The {name} ({name}.json) was made with other code than is here now ({', '.join(changed)}): "
                             "run it again with the code as it is to be frozen. Nothing was frozen.")
    if ((om_dir / "presample").exists() or (om_dir / MANIFEST).exists()) and not fix_note:
        raise SystemExit("Blind-sample files are already on disk: freezing again is allowed only to fix a start that failed before any "
                         "blind file was opened, and needs --fix-note \"what failed and what was changed\". Nothing was frozen.")
    return bridge


def freeze(args) -> None:
    om_dir = Path(args.om_dir)
    bridge = check_before_freeze(om_dir, args.fix_note)
    frozen = {"frozen_at": datetime.datetime.now().isoformat(timespec="seconds"),
              "what": "The code of the 1996-2007 blind run, fixed before any of its prices, returns, implied vols or option rows are pulled.",
              "registration_sha256": sha256(REGISTRATION),
              "bridge": {"sha256": sha256(BRIDGE), **{k: {m: bridge[k][m] for m in ("symbol_days", "mean_difference", "correlation", "gate_passes")}
                                                      for k in ("om_std", "om_chain")}},
              "rehearsal_sha256": sha256(REHEARSAL),
              "versions": versions(), "inputs": input_hashes(om_dir),
              "hashes": {name: sha256(ROOT / name) for name in code_files()}}
    if args.fix_note:
        frozen["fix_note"] = args.fix_note
    FREEZE.write_text(json.dumps(frozen, indent=2) + "\n")
    ledger.record(LEDGER, {"name": "presample_freeze", "hypothesis": "setup",
                           "what": f"Run code, bridge and inputs of the blind run hashed into {FREEZE.name} ({len(frozen['hashes'])} files)."
                                   + (f" Frozen again: {args.fix_note}" if args.fix_note else ""),
                           "numbers": {"sha256": sha256(FREEZE)}})
    print(f"Saved {FREEZE}; {len(frozen['hashes'])} files hashed")


def check_before_run(om_dir: Path) -> dict:
    """Every lock the registration puts on the run, checked before any blind-sample file is opened (file names are listed, not opened)."""
    if started(om_dir):
        raise SystemExit(f"The blind run has already been started (see {LEDGER} and {om_dir / MARKER}). It is run once.")
    if not (fetch.registered() and fetch.frozen()):
        raise SystemExit("The registration or the freeze is not the one in the ledger, or a frozen file changed: not frozen. Nothing was run.")
    frozen = json.loads(FREEZE.read_text())
    if not frozen["bridge"]["om_std"]["gate_passes"]:
        raise SystemExit("The bridge recorded in the freeze fails the registered gate: the run is not done.")
    changed = [name for name in INPUTS if not (om_dir / name).exists() or sha256(om_dir / name) != frozen["inputs"].get(name)]
    if changed:
        raise SystemExit(f"These inputs changed after the freeze: {', '.join(changed)}. Nothing was run.")
    if frozen["versions"] != versions():
        raise SystemExit(f"Package versions changed after the freeze: {frozen['versions']} then, {versions()} now. Nothing was run.")
    missing = [name for name in blind_files() if not (om_dir / "presample" / f"{name}.parquet").exists()]
    if missing:
        raise SystemExit(f"The blind pull is incomplete: {len(missing)} month files are missing ({', '.join(missing[:10])}). Nothing was run.")
    if not (om_dir / MANIFEST).exists():
        raise SystemExit(f"{MANIFEST} is missing: the blind pull did not finish. Nothing was run.")
    return frozen


def blind_run(om_dir: Path) -> dict:
    frozen = check_before_run(om_dir)
    with open(om_dir / MARKER, "x") as f:                              # "x": a second start fails here, from any checkout
        f.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} freeze {frozen.get('frozen_at')}\n")
    try:
        ledger.record(LEDGER, {"name": STARTED, "hypothesis": "presample",
                               "what": "Every frozen check passed; the blind-sample files are opened next. This is the one run, whatever happens after."})
    except BaseException:
        (om_dir / MARKER).unlink()                                      # nothing blind was opened: the start may be made again
        raise

    def record_claims(claims: dict, preds: pd.DataFrame) -> None:      # the deciding numbers are kept before anything reported can fail
        preds.to_parquet(PREDICTIONS, index=False)
        ledger.record(LEDGER, {"name": CLAIMS_SCORED, "hypothesis": "presample", "what": "G1 and G2 scored; the reported comparisons follow.",
                               "numbers": {n: {k: c[k] for k in ("gain", "se", "p", "p_holm", "folds_better", "folds")} for n, c in claims.items()},
                               "verdict": ", ".join(f"{n} {c['outcome']}" for n, c in claims.items())})

    try:
        result = evaluate(om_dir / "presample", *BLIND, om_dir, on_scored=record_claims)
        result.pop("_preds")
        result = {"run_at": datetime.datetime.now().isoformat(timespec="seconds"), "frozen_at": frozen["frozen_at"],
                  "freeze_sha256": sha256(FREEZE), **result}
        with open(RESULT, "x") as f:                                   # "x": never overwrites
            json.dump(result, f, indent=2)
    except BaseException as error:
        ledger.record(LEDGER, {"name": FAILED, "hypothesis": "presample", "what": f"The frozen code failed: {type(error).__name__}: {error}"})
        raise
    ledger.record(LEDGER, {"name": DONE, "hypothesis": "presample", "what": f"The blind test, scored once on {len(result['folds'])} folds.",
                           "numbers": {n: {k: c[k] for k in ("gain", "se", "p", "p_holm", "folds_better", "folds")} for n, c in result["claims"].items()},
                           "verdict": ", ".join(f"{n} {c['outcome']}" for n, c in result["claims"].items())})
    return result


def rehearse(args) -> None:
    om_dir = Path(args.om_dir)
    result = evaluate(om_dir, *SEEN, om_dir)
    preds = result.pop("_preds")
    REHEARSAL.write_text(json.dumps({"what": "The blind run's code on 2008-2017, seen years: a rehearsal, not evidence.", **result,
                                     "code": {name: sha256(ROOT / name) for name in code_files()}}, indent=2) + "\n")
    preds.to_parquet(REHEARSAL.with_name("rehearsal_predictions.parquet"), index=False)
    ledger.record(LEDGER, {"name": "presample rehearsal (seen years)", "hypothesis": "setup",
                           "what": "The run on 2008-2017 in place of the blind sample. Seen years: it checks the code, it is not evidence.",
                           "numbers": {n: {k: c[k] for k in ("gain", "p_holm", "folds")} for n, c in result["claims"].items()},
                           "verdict": ", ".join(f"{n} {c['outcome']}" for n, c in result["claims"].items())})
    print(f"Saved {REHEARSAL}")


def main():
    parser = argparse.ArgumentParser(description="V8: rehearse, freeze and run once the 1996-2007 blind test")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, action in (("rehearse", rehearse), ("freeze", freeze), ("run", lambda a: blind_run(Path(a.om_dir)))):
        command = commands.add_parser(name)
        command.add_argument("--om-dir", required=True, help="The folder fetch_optionmetrics.py writes")
        if name == "freeze":
            command.add_argument("--fix-note", help="After the blind pull: what failed before any blind file was opened, and the fix")
        command.set_defaults(action=action)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
