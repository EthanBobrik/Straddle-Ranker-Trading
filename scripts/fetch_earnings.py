"""
V8: quarterly earnings announcement dates and times from I/B/E/S on WRDS, for every name in the OptionMetrics universe.

Runs with the separate WRDS environment (one connection, so one Duo push per command):

    WRDS_USERNAME=<username> ~/.venvs/wrds/bin/python scripts/fetch_earnings.py probe --data-dir <dir>
    WRDS_USERNAME=<username> ~/.venvs/wrds/bin/python scripts/fetch_earnings.py fetch --data-dir <dir>

    probe   can this account read ibes.act_epsus, and how many quarterly EPS announcements match the universe's
            CUSIPs (row counts only)
    fetch   writes <dir>/earnings_ibes.parquet: [cusip, ticker, pends, anndats, anntims], one row per quarterly
            EPS announcement of any CUSIP the universe's names ever had (OptionMetrics secnmd), 1995 to 2025-04-22

The names are matched by 8-digit CUSIP, which both OptionMetrics' secnmd and I/B/E/S's act_epsus carry;
scripts/earnings_v8.py ties each announcement to a secid only while that CUSIP was the secid's.
Every query goes through fetch_optionmetrics.query, so the same date rules hold (nothing after 2025-04-22).
The file is licensed data and stays in the git-ignored data folder.
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import fetch_optionmetrics as fom

FIRST = pd.Timestamp("1995-01-01")       # a year before the data starts: the first projected dates come from 1995
OUT = "earnings_ibes.parquet"
COLUMNS = "cusip, ticker, pends, anndats, anntims"
WHERE = "cusip = ANY(%(c)s) AND measure = 'EPS' AND pdicity = 'QTR' AND anndats BETWEEN %(first)s AND %(last)s"


def universe_cusips(data_dir: Path) -> list[str]:
    """Every 8-digit CUSIP any universe secid has carried (from the secnmd copy the OptionMetrics pull saved)."""
    secids = set(pd.read_parquet(data_dir / "universe.parquet")["secid"].astype("int64"))
    names = pd.read_parquet(data_dir / "meta" / "secnmd.parquet", columns=["secid", "cusip"]).dropna()
    names = names[names["secid"].astype("int64").isin(secids)]
    return sorted({c for c in names["cusip"].astype(str) if len(c) == 8})


def main():
    parser = argparse.ArgumentParser(description="I/B/E/S quarterly earnings announcements for the V8 universe")
    parser.add_argument("command", choices=["probe", "fetch"])
    parser.add_argument("--data-dir", required=True, help="The OptionMetrics folder, e.g. <main checkout>/data/optionmetrics")
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    cusips = universe_cusips(data_dir)
    print(f"{len(cusips):,} CUSIPs for the universe", flush=True)
    import wrds                                   # imported here so the CUSIP list can be tested without the package
    db = wrds.Connection(wrds_username=os.environ.get("WRDS_USERNAME", ""))
    try:
        if args.command == "probe":
            counts = fom.query(db, f"SELECT count(*) AS rows, count(DISTINCT cusip) AS cusips FROM ibes.act_epsus WHERE {WHERE}",
                               FIRST, fom.END, c=cusips)
            print(counts.to_string(index=False))
        else:
            rows = fom.query(db, f"SELECT {COLUMNS} FROM ibes.act_epsus WHERE {WHERE}", FIRST, fom.END, c=cusips)
            rows.to_parquet(data_dir / OUT, index=False)
            print(f"{len(rows):,} announcements of {rows['cusip'].nunique():,} CUSIPs -> {data_dir / OUT}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
