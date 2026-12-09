"""
V8: register the blind test on 1996-2007 before any of its prices or implied vols are pulled.

    python scripts/preregister_presample.py --dry-run     # print it, write nothing
    python scripts/preregister_presample.py               # write it once and hash it into the ledger

OptionMetrics reaches back to 1996; the project's own data start in 2008. Those twelve
years are the one sample nobody here has looked at, so a test on them only counts if
the claims, the rows, the folds and the deciding rule are fixed first. This writes
runs/v8/preregistration_presample.json and records its sha256 in runs/v8/ledger.json.
scripts/fetch_optionmetrics.py refuses to pull anything dated before 2008, other than
option volume and counts, unless this file exists, its hash matches the ledger, and the
run code is frozen (runs/v8/presample_freeze.json).

The power numbers come from the V7 development forecasts of the same two claims
(runs/liquid_core_v7_holdout/development_predictions.parquet); no new forecast is made.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from volregime.evaluation.second_holdout import CLAIMS, HORIZON, MODELS, STATIC
from volregime.evaluation.stat_tests import per_sample_qlike
from volregime.evaluation.verdict import EWC_DF, fold_gains, fold_test
from volregime.utils import ledger

OUT = ROOT / "runs" / "v8" / "preregistration_presample.json"
LEDGER = ROOT / "runs" / "v8" / "ledger.json"
DEVELOPMENT = ROOT / "runs" / "liquid_core_v7_holdout" / "development_predictions.parquet"
FAMILY = len(CLAIMS)
ASSUMED_FOLDS = 38              # (about 2,950 panel days from 1996-04 to 2007 - 22 purge - 504 training) // 63; the run uses the real count


def power(preds: pd.DataFrame) -> dict:
    """Per claim: the development fold test, and the chance the blind test's fold test passes Holm on ASSUMED_FOLDS folds."""
    truth = preds["target_rv"].to_numpy()
    critical = lambda alpha: float(stats.t.ppf(1 - alpha / 2, EWC_DF))
    out = {}
    for name, claim in CLAIMS.items():
        loss = lambda column: per_sample_qlike(preds[column].to_numpy(), truth)
        gains = fold_gains(loss(claim["candidate"]), loss(claim["reference"]), preds["date"].to_numpy(), preds["fold"].to_numpy())
        dev = fold_test(gains)
        se = dev["se"] * np.sqrt(dev["folds"] / ASSUMED_FOLDS)     # shortcut: same long-run spread and mean as 2018-2025 on 12 names
        chance = lambda alpha: float(stats.nct.sf(critical(alpha), EWC_DF, dev["gain"] / se))
        out[name] = {
            "development": {**dev, "fold_lag1_autocorrelation": float(gains.sort_index().autocorr(1))},
            "se_expected": se,
            "power_holm_worst": chance(0.05 / FAMILY),
            "power_holm_best": chance(0.05),
        }
    return out


def registration(numbers: dict, written_at: str, probe_note: str) -> dict:
    return {
        "what": "SurfaceAlpha V8: the blind test on 1996-2007, written before any price, implied vol or return of those years was pulled.",
        "written_at": written_at,
        "status_when_written": (
            "From OptionMetrics only table and column names, row-count estimates and one day of SPY rows (2024-06-03) have been read, "
            "plus " + probe_note + " The project's own data start in 2008; no forecast has been scored before 2010-04. "
            "This text was revised once before it was hashed, after an adversarial review of a draft; the draft was never hashed."),
        "claims": {name: {**CLAIMS[name], "horizon": HORIZON} for name in CLAIMS},
        "not_claimed": [
            "G3 (earnings flags at 5 days): H1 was INCONCLUSIVE in V7, so it is not a claim, as in the second holdout.",
            "the network, the option-flow features, the surface shape and the straddle trade",
        ],
        "universe": {
            "rule": ("For each calendar year Y from 1996 to 2007, the 200 securities with the largest total option volume (calls plus "
                     "puts, OptionMetrics opvold) over year Y-1, of any issue type except indices (securd index_flag = 1); ties by "
                     "lower secid. For 1996, which has no earlier year, the volume of 1996's first 21 trading days; 1996 rows only "
                     "ever train, since the first test window starts later. As computed by fetch_optionmetrics.universe."),
            "membership": ("A (secid, day) row is scored or trained on only when the secid is in the universe of that day's year. "
                           "The panel key is the OptionMetrics secid (int64), never a ticker, so a reused or changed ticker does not "
                           "merge or split a security."),
            "not_added": "The 14 current names are not added by hand: choosing them would use hindsight. Those among the 200 in a year are in.",
        },
        "inputs": {
            "log_return": ("log(1 + return) from OptionMetrics secprd (total return, as the development data use the dividend-adjusted "
                           "close), for every secid that is a member in any year, over 1996-01-02 to 2008-02-29 whatever its member "
                           "years: HAR terms and targets are computed on the whole series and membership only filters rows. No "
                           "delisting return is added; a row whose 21-day target runs past the security's last price has no target "
                           "and is dropped, and the run counts those rows."),
            "har": MODELS["har"],
            "log_iv21": ("log(iv * sqrt(21 / 252)), the scaling of surface_factors.delta_surface_factors, where iv is OptionMetrics' "
                         "own 30-day at-the-money-forward implied vol (stdopd, days = 30): the mean of the call and the put, or the "
                         "one that exists; missing if neither does. Chosen over the project's own function because the probe's "
                         "counts show 2 to 10 near-the-money option rows per name and day before 2008 (|delta| 0.30-0.70, 14-66 "
                         "days), too few for that function's two at-the-money expiries on many days, and the days it would lose "
                         "are not random (calm, high-priced names with wide strike spacing). stdopd has a row for every member on "
                         "every sampled day. The models are fitted only on 1996-2007 rows, so this source's level need not match "
                         "the development source's."),
            "target_rv": "log realised vol over the next 21 trading days (volregime.data.targets.forward_log_rv), as in V7.",
            "rows": ("Member rows dated 1996-01-02 to 2007-12-31 where every input of both models and the target are present "
                     "(scripts/probe_horizons.complete_rows with second_holdout.MODELS)."),
        },
        "bridge": ("A check that the mapping is not broken, not a gate on levels (the models never see development rows). On "
                   "2008-01-02 to 2025-04-22, for the current names in both sources: log_iv21 as defined above against the "
                   "development source's (built as V7 built it, exclude = the days in dropped_dates.csv), over the days both "
                   "have. The run is not done if |mean difference| > 0.10 or the correlation of the two is below 0.90. The V7 "
                   "statistic (|mean difference| <= 0.03, scripts/bridge_check.compare) is reported."),
        "folds": {
            "rule": ("scripts/probe_improvements.earlier_windows(dates, first_start = 2008-01-02, test_size = 63, horizon = 21, "
                     "min_train_days = 504), where dates are the distinct dates of the complete rows. The run checks that the "
                     "last window ends on the last of those dates."),
            "fitting": ("scripts/probe_improvements.walk_forward with feature_sets = second_holdout.MODELS and static_bases = "
                        "second_holdout.STATIC: least squares refit per window on every complete row dated at least 22 days "
                        "before it, each model with its own QLIKE level constant fitted on its training rows. A window that "
                        "walk_forward skips (fewer than 500 training rows) is named in the result."),
            "count": (f"Whatever earlier_windows returns (about {ASSUMED_FOLDS} expected); a different count is not a deviation, "
                      "and the power below is not recomputed after the data are seen."),
        },
        "test": {
            "loss": "per-sample QLIKE (per_sample_qlike).",
            "gain_per_fold": "verdict.fold_gains: reference minus candidate loss, averaged over symbols per day, then over the fold's days.",
            "statistic": (f"verdict.fold_test: the equal-weighted cosine test (Lazarus, Lewis, Stock and Watson 2018) of the fold "
                          f"gains against zero, {EWC_DF} cosines, Student's t with {EWC_DF} degrees of freedom, two-sided. Folds are "
                          "the unit because the daily loss differences stay correlated to about lag 42 (0.09 at lags 21-30 for G1 on "
                          "the V7 development forecasts), which a 20-lag HAC test understates; neighbouring folds are still "
                          "correlated (0.15 for G1), which a plain t-test over folds would ignore (about 9% false rejections at 5% "
                          "in simulation, against about 5.3% for this test; tests/test_presample_outcome.py)."),
            "correction": f"Holm over the {FAMILY} claims (verdict.presample_verdicts).",
            "outcomes": {
                "CONFIRMED": "gain > 0, Holm p < 0.05, and the gain still positive without the fold of the largest gain and in "
                             "each half of the folds, so one stress fold cannot carry it (verdict.presample_outcome). Halves are "
                             "split in fold order at K // 2; with an odd K the later half has the extra fold.",
                "REVERSED": "the mirror: gain < 0, Holm p < 0.05, negative without the fold of the smallest gain and in each half.",
                "NOT CONFIRMED": "anything else.",
            },
        },
        "power": {
            "note": (f"From the V7 development forecasts of the same claims (12 symbols, 28 folds): the fold test's mean gain and "
                     f"standard error, the error scaled to {ASSUMED_FOLDS} folds, noncentral t with {EWC_DF} degrees of freedom. "
                     "It ignores the wider universe, a different effect before 2008 and the robustness conditions, so it is "
                     "rough. Worst case: Holm's first step (5% / 2); best case: its last (5%). G2's power is low because one "
                     "fold (2020-01-15 to 2020-04-14) widens the spread of its fold gains; its development gain does pass the "
                     "robustness conditions."),
            **numbers,
        },
        "freeze_and_run": [
            "Before any 1996-2007 price, return, implied vol or option row is pulled, the OptionMetrics adapter, the panel build "
            "and the run script are written and tested on 2008 and later data, including one full rehearsal of the run with "
            "2008-2017 in place of the blind sample (reported as seen years).",
            "The bridge is run again with the code as frozen, and its result goes into the freeze; the run refuses to start "
            "unless that recorded result passes.",
            "The sha256 of the adapter, the panel build, the run script and scripts/fetch_optionmetrics.py (the universe query "
            "and the pull), with the package versions, go into runs/v8/presample_freeze.json, and that file's own sha256 goes into "
            "the ledger. fetch_optionmetrics.py refuses any pre-2008 value unless the freeze file is the one in the ledger and no "
            "file it lists has changed; the run refuses to start on the same condition.",
            "Every attempt is written to the ledger before it opens a blind-sample file. The first attempt that opens one is the "
            "run, whatever happens after: if it fails, the failure is the result, reported with the frozen code's output. Only a "
            "failure raised before any blind-sample file is opened may be fixed and the run started again, with the fix recorded. "
            "A deviation is reported next to the outcomes and never replaces them.",
        ],
        "reported_not_deciding": [
            "per-fold gains and the number of folds each side wins",
            "the panel Diebold-Mariano statistic with 20 lags and with round(1.3 * sqrt(days)) lags, with its fixed-b critical value",
            "the same comparison on the rows of the 14 current names only (their secids as fetch_optionmetrics.current_secids gives them)",
            "the same comparison with log_iv21 built by the project's own function (volregime.data.linear_panel.build_panel, "
            "unchanged, no exclude) from OptionMetrics opprcd: expiration = exdate, moved to the Friday before when exdate is a "
            "Saturday; strike = strike_price / 1000; bid = best_bid; ask = best_offer; vol = impl_volatility; standard contracts "
            "only (ss_flag '0' or empty); pulled with 13-67 days to expiry and |delta| 0.30-0.70",
            "the share of member secid-days without log_iv21, by year and by price bucket, for both implied vols, and the rows "
            "dropped because a security stopped trading inside its target window",
        ],
        "runs": 1,
        "data_discipline": [
            "Nothing dated after 2025-04-22 is pulled from OptionMetrics.",
            "Until the freeze, only option volume and the probe's counts (above) of 1996-2007 are read. After it, the blind-sample files go to data/optionmetrics/presample/ and are opened only by the run.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Register the pre-2008 blind test")
    parser.add_argument("--dry-run", action="store_true", help="Print the registration, write nothing")
    parser.add_argument("--date", default=pd.Timestamp.now().strftime("%Y-%m-%d"))
    parser.add_argument("--probe", default=None, help="probe.json of fetch_optionmetrics.py, if the size probe has run")
    args = parser.parse_args()

    if OUT.exists() and not args.dry_run:
        sys.exit(f"{OUT} exists. A registration is written once; change nothing and record any deviation at the run.")
    if args.probe:
        probe = json.loads(Path(args.probe).read_text())
        probe_note = (f"the size probe of {probe['at'][:10]} (fetch_optionmetrics.py probe). On 1996-2007 it read option volume "
                      f"(to rank the universe) and, on four days a year, counts: rows per table for the universe, option rows with "
                      f"14-66 days to expiry and |delta| 0.30-0.70, how many of them have an implied vol, a delta and an expiry "
                      f"indicator, how many distinct expiry indicators there are, and how many are AM-settled. No price, return, "
                      f"implied vol or delta value.")
    else:
        probe_note = "nothing else."
    text = json.dumps(registration(power(pd.read_parquet(DEVELOPMENT)), args.date, probe_note), indent=2) + "\n"
    if args.dry_run:
        print(text)
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    ledger.record(LEDGER, {"name": "preregistration_presample", "hypothesis": "setup",
                           "what": "Claims G1 and G2, universe, folds and rule of the 1996-2007 blind test, written before its data were pulled.",
                           "numbers": {"sha256": digest}})
    print(f"Saved {OUT} (sha256 {digest[:12]}…) and its ledger entry.")


if __name__ == "__main__":
    main()
