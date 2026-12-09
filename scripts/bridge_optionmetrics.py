"""
V8, step 4: is the OptionMetrics mapping sound? Its 30-day implied vol against the development source's.

    ACTIVE_SYMBOLS=liquid_core DATA_DIR=<main checkout>/data/liquid_core_v6 \
        python scripts/bridge_optionmetrics.py --om-dir <main checkout>/data/optionmetrics

On 2008-01-02 to 2025-04-22, for the current names, log_iv21 three ways:

    development   the development source's, built as V7 built it (holdout_v7._development_panel:
                  one expiry per band, the canonical filters, the days in dropped_dates.csv left out)
    om_std        OptionMetrics' own 30-day at-the-money vol (data/optionmetrics.log_iv21): what the
                  blind test of 1996-2007 uses (runs/v8/preregistration_presample.json)
    om_chain      the project's function on OptionMetrics' option rows: reported there, deciding nothing.
                  Reported also before and after 2015-02: until then OptionMetrics' Saturday expiries
                  move to the Friday and the development source's stay, a one-day gap in days to expiry

The registered gate is on om_std: the blind run is not done if |mean difference| > 0.10 or the
correlation with the development source is below 0.90. The V7 statistic (|mean difference|
<= 0.03, bridge_check.compare) is reported for both. Writes runs/v8/bridge.json and a ledger entry.
"""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bridge_check import compare
from holdout_v7 import _development_panel
from probe_surface_factors import DEVELOPMENT_END
from volregime.data import optionmetrics as om
from volregime.data.linear_panel import EXPIRY_BANDS, EXPIRY_WINDOW, build_panel, one_expiry_per_band, thin
from volregime.utils import ledger
from volregime.utils.config import load_config

START = pd.Timestamp("2008-01-02")
SATURDAY_EXPIRIES_END = pd.Timestamp("2015-02-01")
CHAIN_READ = ["secid", "date", "exdate", "cp_flag", "strike_price", "best_bid", "best_offer", "impl_volatility", "delta", "gamma",
              "theta", "vega", "ss_flag"]
GATE = {"largest_mean_difference": 0.10, "smallest_correlation": 0.90}
OUT = ROOT / "runs" / "v8" / "bridge.json"
# Files every report of the blind run's code records besides the modules it loaded: what they read without importing it.
FROZEN_FILES = [f"configs/{name}.yaml" for name in ("backtest", "data", "default", "model", "symbols", "training")] + [
                "runs/v8/preregistration_presample.json", "scripts/fetch_optionmetrics.py"]
LEDGER = ROOT / "runs" / "v8" / "ledger.json"


def fetch_module():
    """scripts/fetch_optionmetrics.py, for its name lookup (it cannot import the project: it runs in the WRDS environment)."""
    spec = importlib.util.spec_from_file_location("fetch_optionmetrics", ROOT / "scripts" / "fetch_optionmetrics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def code_hashes() -> dict[str, str]:
    """The sha256 of every project file loaded now (under src/ and scripts/), keyed by its path under the project folder."""
    out = {}
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if path and any(folder in Path(path).resolve().parents for folder in (ROOT / "src", ROOT / "scripts")):
            path = Path(path).resolve()
            out[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(sorted(out.items()))


def recorded_code() -> dict[str, str]:
    """code_hashes() and the FROZEN_FILES: what a report records it was made with, and the freeze checks against the files now."""
    return dict(sorted({**code_hashes(), **{name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in FROZEN_FILES}}.items()))


def om_chains(folder: Path, secids: list[int]) -> pd.DataFrame:
    """The current names' option rows, read a month at a time and cut to one expiry per band as read (the full table does not fit in memory)."""
    pieces = []
    for path in sorted(f for f in folder.glob("*.parquet") if not f.name.startswith("._")):
        rows = pd.read_parquet(path, columns=CHAIN_READ)
        rows = om.chain(rows[rows["secid"].isin(secids) & (pd.to_datetime(rows["date"]) <= DEVELOPMENT_END)])
        pieces.extend(one_expiry_per_band(thin(part, *EXPIRY_WINDOW)) for _, part in rows.groupby("act_symbol"))
    return pd.concat(pieces, ignore_index=True)


def gate(new: pd.DataFrame, old: pd.DataFrame) -> dict:
    """compare() plus the correlation of the two on their common symbol-days, and whether the registered gate passes."""
    out = compare(new, old)
    both = new.merge(old, on=["date", "symbol"], suffixes=("_new", "_old"))
    out["correlation"] = float(np.corrcoef(both["log_iv21_new"], both["log_iv21_old"])[0, 1])
    out["gate_passes"] = bool(abs(out["mean_difference"]) <= GATE["largest_mean_difference"]
                              and out["correlation"] >= GATE["smallest_correlation"])
    return out


def main():
    parser = argparse.ArgumentParser(description="V8: OptionMetrics' 30-day implied vol against the development source's")
    parser.add_argument("--om-dir", required=True, help="The folder fetch_optionmetrics.py wrote")
    args = parser.parse_args()
    om_dir = Path(args.om_dir)

    config = load_config()
    symbols = config["active_symbols_list"]
    fetch = fetch_module()
    if sorted(symbols) != sorted(fetch.CURRENT):
        raise SystemExit(f"The bridge is registered for the current names {fetch.CURRENT}; ACTIVE_SYMBOLS gives {symbols}. Set ACTIVE_SYMBOLS=liquid_core.")
    current = fetch.pick_current(pd.read_parquet(om_dir / "meta" / "secnmd.parquet"))
    ticker = dict(zip(current["secid"], current["ticker"]))
    secids = [s for s, t in ticker.items() if t in symbols]
    window = lambda t: t[(t["date"] >= START) & (t["date"] <= DEVELOPMENT_END)]

    development = window(_development_panel(config, symbols)[["date", "symbol", "log_iv21"]])
    std = om.log_iv21(om.read_months(om_dir / "stdopd", end=DEVELOPMENT_END))
    std = window(std[std["symbol"].isin(secids)].assign(symbol=lambda t: t["symbol"].map(ticker)))

    chains = om_chains(om_dir / "chain_full", secids)
    secprd = om.read_months(om_dir / "secprd", columns=["secid", "date", "return"], end=DEVELOPMENT_END + pd.Timedelta(days=45))
    returns = om.returns(secprd[secprd["secid"].isin(secids)])
    by_secid = {s: part for s, part in chains.groupby(chains["act_symbol"].astype("int64"))}
    panel = build_panel(secids, lambda s: by_secid.get(s, chains.iloc[:0]), returns, config["data"]["filters"], EXPIRY_BANDS,
                        end=DEVELOPMENT_END)
    via_chain = window(panel[["date", "symbol", "log_iv21"]].assign(symbol=lambda t: t["symbol"].map(ticker)))

    result = {"window": [str(START.date()), str(DEVELOPMENT_END.date())], "gate": GATE, "secids": {t: int(s) for s, t in ticker.items()},
              "om_std": gate(std, development), "om_chain": gate(via_chain, development),
              "om_chain_before_2015_02": compare(via_chain[via_chain["date"] < SATURDAY_EXPIRIES_END],
                                                 development[development["date"] < SATURDAY_EXPIRIES_END]),
              "om_chain_from_2015_02": compare(via_chain[via_chain["date"] >= SATURDAY_EXPIRIES_END],
                                               development[development["date"] >= SATURDAY_EXPIRIES_END]),
              "om_std_vs_om_chain": compare(std, via_chain),
              "code": recorded_code()}                       # the freeze accepts this bridge only for this code
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    ledger.record(LEDGER, {"name": "bridge_optionmetrics", "hypothesis": "setup",
                           "what": "OptionMetrics' 30-day implied vol against the development source's, 2008 to 2025-04-22.",
                           "numbers": {k: {m: result[k][m] for m in ("symbol_days", "mean_difference", "correlation", "gate_passes")}
                                       for k in ("om_std", "om_chain")}})
    for k in ("om_std", "om_chain"):
        r = result[k]
        print(f"{k}: {r['symbol_days']} symbol-days, mean difference {r['mean_difference']:+.4f}, correlation {r['correlation']:.3f}, "
              f"V7 rule (0.03) {'passes' if r['passes'] else 'fails'}, registered gate {'passes' if r['gate_passes'] else 'FAILS'}")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
