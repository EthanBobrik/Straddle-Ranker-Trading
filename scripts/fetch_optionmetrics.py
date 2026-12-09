"""
V8: OptionMetrics (IvyDB US on WRDS) for the universe in reports/V8_OptionMetrics_Plan.md.

Runs with the separate WRDS environment (the wrds package needs pandas 2):

    WRDS_USERNAME=<username> ~/.venvs/wrds/bin/python scripts/fetch_optionmetrics.py probe --data-dir <dir>
    WRDS_USERNAME=<username> ~/.venvs/wrds/bin/python scripts/fetch_optionmetrics.py fetch --data-dir <dir>

Each command opens one connection, so one Duo push.

    probe   the universe (per year, the 200 underlyings with the most option volume the
            year before, no indices), the secids of the 14 current names, and an estimate
            of every table's rows and bytes from a few sampled days a year. Reads volume,
            row counts and NULL counts only; no price or implied vol.
    fetch   the tables for --first-year to --last-year (default 2008 to 2025), one parquet
            file per table and month, skipping files already on disk so a dropped connection
            resumes. Prices and the standardized and surface vols cover every secid that is in
            the universe in any of those years, so HAR terms and targets run across a name's
            entry and exit; the chains follow each year's universe.

Two date rules hold for every query (`query` refuses SQL without the bound):
    nothing dated after 2025-04-22 (the spent first holdout starts the next day);
    nothing dated before 2008 except option volume and row counts, unless the blind test of 1996-2007 is
    registered (runs/v8/preregistration_presample.json, its sha256 in runs/v8/ledger.json) and the code
    of its run is frozen (runs/v8/presample_freeze.json, every file in it unchanged).
    Those years are written under <data-dir>/presample/, which nothing but the run opens.
"""

import argparse
import datetime
import hashlib
import io
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
END = pd.Timestamp("2025-04-22")                 # last development day; later rows belong to the spent holdout
PRESAMPLE_END = pd.Timestamp("2007-12-31")       # last day of the blind sample
FIRST_YEAR, LAST_YEAR = 1996, END.year
TOP_N = 200
CURRENT = ["SPY", "QQQ", "IWM", "GS", "AAPL", "MSFT", "AMZN", "GOOGL", "TSLA", "NVDA", "META", "JPM", "XOM", "AVGO"]
REGISTRATION = ROOT / "runs" / "v8" / "preregistration_presample.json"
LEDGER = ROOT / "runs" / "v8" / "ledger.json"
FREEZE = ROOT / "runs" / "v8" / "presample_freeze.json"     # the run code's hashes, written before any blind-sample value is pulled
STOP_GB = 50.0

# What is pulled, by table (reports/V8_OptionMetrics_Plan.md). Days to expiry are calendar days.
FULL_CHAIN_DTE = (1, 200)                        # the 14 names: every strike
NEAR_CHAIN_DTE = (13, 67)                        # other names: the bands of data/linear_panel.py (14-66), one day wider for Saturday expiries
NEAR_ABS_DELTA = (0.30, 0.70)
STD_DAYS = (10, 30, 60, 91)
SURFACE_DAYS, SURFACE_DELTAS = 30, (-50, -25, 25, 50)
CHAIN_COLUMNS = ["secid", "date", "exdate", "last_date", "cp_flag", "strike_price", "best_bid", "best_offer", "volume",
                 "open_interest", "impl_volatility", "delta", "gamma", "vega", "theta", "optionid", "cfadj", "am_settlement",
                 "contract_size", "ss_flag", "forward_price", "expiry_indicator"]


# ── the date rules ──

def ledger_hash(name: str, latest: bool = False) -> str | None:
    """The sha256 recorded by the first (or, with `latest`, the last) ledger entry called `name`, if any."""
    if not LEDGER.exists():
        return None
    entries = [e for e in json.loads(LEDGER.read_text()) if e.get("name") == name]
    return entries[-1 if latest else 0].get("numbers", {}).get("sha256") if entries else None


def registered() -> bool:
    """True when the blind test's registration exists and its sha256 is the one in the ledger."""
    return REGISTRATION.exists() and hashlib.sha256(REGISTRATION.read_bytes()).hexdigest() == ledger_hash("preregistration_presample")


def frozen() -> bool:
    """True when the freeze file is the latest one in the ledger (a re-freeze after a recorded fix replaces it) and no file it lists has changed."""
    if not FREEZE.exists() or hashlib.sha256(FREEZE.read_bytes()).hexdigest() != ledger_hash("presample_freeze", latest=True):
        return False
    hashes = json.loads(FREEZE.read_text()).get("hashes", {})
    return bool(hashes) and all((ROOT / name).exists() and hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
                                for name, digest in hashes.items())


def check_window(first, last, counts_only: bool = False) -> None:
    """Refuse a request for days after END, or for days of the blind sample before it is registered."""
    first, last = pd.Timestamp(first), pd.Timestamp(last)
    if last > END:
        raise ValueError(f"Asked for days to {last.date()}; nothing after {END.date()} is pulled (the spent first holdout).")
    if first <= PRESAMPLE_END and not counts_only and not (registered() and frozen()):
        raise ValueError(f"Asked for {first.date()}: days before 2008 are the blind sample. It must be registered "
                         f"(scripts/preregister_presample.py) and its run code frozen ({FREEZE.name}) first; "
                         f"only option volume and row counts may be read before that.")


def query(db, sql: str, first, last, counts_only: bool = False, **params) -> pd.DataFrame:
    """Run `sql`, which must bound its dates by %(first)s and %(last)s, after the date rules pass."""
    if "%(first)s" not in sql or "%(last)s" not in sql:
        raise ValueError("Every dated query bounds its dates with %(first)s and %(last)s.")
    check_window(first, last, counts_only)
    params.update(first=pd.Timestamp(first).date(), last=pd.Timestamp(last).date())
    return db.raw_sql(sql, params=params, date_cols=None)


def year_window(year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    return pd.Timestamp(f"{year}-01-01"), min(pd.Timestamp(f"{year}-12-31"), END)


# ── metadata and the universe ──

def pick_current(names: pd.DataFrame) -> pd.DataFrame:
    """Of the secnmd rows, per current ticker the security that carried it last by END: [secid, effect_date, ticker, ...]."""
    names = names[names["ticker"].isin(CURRENT) & (pd.to_datetime(names["effect_date"]) <= END)]
    last = names.sort_values("effect_date").groupby("ticker").tail(1)
    return last.assign(secid=last["secid"].astype("int64")).sort_values("ticker").reset_index(drop=True)


def current_secids(db) -> pd.DataFrame:
    """The secid of each current name (pick_current)."""
    return pick_current(db.raw_sql(f"""SELECT secid, effect_date, ticker, issuer, issue, class FROM optionm.secnmd
                                       WHERE ticker = ANY(%(t)s) AND effect_date <= '{END.date()}'""", params={"t": CURRENT}))


def universe(db, n: int = TOP_N) -> pd.DataFrame:
    """Per year Y, the n secids with the most option volume (calls plus puts) over Y-1; 1996 uses its first 21 trading days."""
    sql = """
        WITH yearly AS (
            SELECT secid, EXTRACT(YEAR FROM date)::int + 1 AS year, SUM(volume) AS volume
            FROM optionm.opvold
            WHERE date BETWEEN %(first)s AND %(last)s AND date <= '2024-12-31' AND cp_flag IN ('C', 'P')
            GROUP BY 1, 2),
        first_days AS (
            SELECT DISTINCT date FROM optionm.opvold
            WHERE date BETWEEN '1996-01-01' AND '1996-12-31' AND date BETWEEN %(first)s AND %(last)s
            ORDER BY date LIMIT 21),
        start AS (
            SELECT secid, 1996 AS year, SUM(volume) AS volume
            FROM optionm.opvold WHERE date IN (SELECT date FROM first_days) AND cp_flag IN ('C', 'P')
            GROUP BY 1),
        ranked AS (
            SELECT v.secid, v.year, v.volume,
                   ROW_NUMBER() OVER (PARTITION BY v.year ORDER BY v.volume DESC, v.secid) AS rank
            FROM (SELECT * FROM yearly UNION ALL SELECT * FROM start) v
            JOIN optionm.securd s ON s.secid = v.secid
            WHERE COALESCE(s.index_flag, '0') <> '1' AND v.volume > 0)
        SELECT secid, year, volume, rank FROM ranked WHERE rank <= %(n)s AND year <= %(last_year)s ORDER BY year, rank"""
    table = query(db, sql, f"{FIRST_YEAR}-01-01", END, counts_only=True, n=n, last_year=LAST_YEAR)
    return table.astype({"secid": "int64", "year": "int64", "rank": "int64"})


# ── the probe ──

def sample_days(db, year: int, secids: list[int]) -> list[pd.Timestamp]:
    """Up to four trading days in `year` (the first on or after the 15th of Feb, May, Aug and Nov), not after END."""
    days = []
    for month in (2, 5, 8, 11):
        start = pd.Timestamp(year=year, month=month, day=15)
        if start > END:
            break
        got = query(db, """SELECT MIN(date) AS d FROM optionm.opvold
                           WHERE secid = ANY(%(s)s) AND date BETWEEN %(first)s AND %(last)s""",
                    start, min(start + pd.Timedelta(days=10), END), counts_only=True, s=secids)
        if got["d"].notna().any():
            days.append(pd.Timestamp(got["d"].iloc[0]))
    return days


def day_counts(db, day: pd.Timestamp, full: list[int], near: list[int]) -> dict:
    """Row and NULL counts of one day, per table; no price or implied vol is read."""
    y = day.year
    chain = query(db, f"""
        SELECT (secid = ANY(%(full)s)) AS full_chain, COUNT(*) AS rows, COUNT(impl_volatility) AS with_iv,
               COUNT(delta) AS with_delta, COUNT(expiry_indicator) AS with_expiry_indicator,
               COUNT(DISTINCT expiry_indicator) AS expiry_indicator_values, SUM((am_settlement = 1)::int) AS am_settled
        FROM optionm.opprcd{y}
        WHERE date BETWEEN %(first)s AND %(last)s AND (
              (secid = ANY(%(full)s) AND exdate - date BETWEEN %(f0)s AND %(f1)s)
           OR (secid = ANY(%(near)s) AND exdate - date BETWEEN %(n0)s AND %(n1)s AND ABS(delta) BETWEEN %(d0)s AND %(d1)s))
        GROUP BY 1""", day, day, counts_only=True, full=full, near=near, f0=FULL_CHAIN_DTE[0], f1=FULL_CHAIN_DTE[1],
                  n0=NEAR_CHAIN_DTE[0], n1=NEAR_CHAIN_DTE[1], d0=NEAR_ABS_DELTA[0], d1=NEAR_ABS_DELTA[1])
    every = full + near
    other = lambda table, extra="": int(query(db, f"""SELECT COUNT(*) AS n FROM optionm.{table}
        WHERE secid = ANY(%(s)s) AND date BETWEEN %(first)s AND %(last)s {extra}""", day, day, counts_only=True, s=every,
        days=list(STD_DAYS), sd=SURFACE_DAYS, deltas=list(SURFACE_DELTAS))["n"].iloc[0])
    out = {"date": str(day.date()),
           "secprd": other(f"secprd{y}"),
           "stdopd": other(f"stdopd{y}", "AND days = ANY(%(days)s)"),
           "vsurfd": other(f"vsurfd{y}", "AND days = %(sd)s AND delta = ANY(%(deltas)s)")}
    for _, row in chain.iterrows():
        key = "chain_full" if row["full_chain"] else "chain_near"
        out[key] = {k: int(row[k]) for k in ("rows", "with_iv", "with_delta", "with_expiry_indicator",
                                             "expiry_indicator_values", "am_settled")}
    return out


def bytes_per_row(db, full: list[int], near: list[int], day: pd.Timestamp) -> dict:
    """Parquet (zstd) bytes per row of each table, measured on one 2008-or-later day of real rows."""
    y = day.year
    frames = {
        "chain_full": query(db, f"""SELECT {", ".join(CHAIN_COLUMNS)} FROM optionm.opprcd{y}
            WHERE secid = ANY(%(s)s) AND date BETWEEN %(first)s AND %(last)s AND exdate - date BETWEEN %(a)s AND %(b)s""",
                            day, day, s=full, a=FULL_CHAIN_DTE[0], b=FULL_CHAIN_DTE[1]),
        "chain_near": query(db, f"""SELECT {", ".join(CHAIN_COLUMNS)} FROM optionm.opprcd{y}
            WHERE secid = ANY(%(s)s) AND date BETWEEN %(first)s AND %(last)s AND exdate - date BETWEEN %(a)s AND %(b)s
              AND ABS(delta) BETWEEN %(d0)s AND %(d1)s""", day, day, s=near, a=NEAR_CHAIN_DTE[0], b=NEAR_CHAIN_DTE[1],
                            d0=NEAR_ABS_DELTA[0], d1=NEAR_ABS_DELTA[1]),
        "secprd": query(db, f"SELECT * FROM optionm.secprd{y} WHERE secid = ANY(%(s)s) AND date BETWEEN %(first)s AND %(last)s",
                        day, day, s=full + near),
        "stdopd": query(db, f"""SELECT * FROM optionm.stdopd{y} WHERE secid = ANY(%(s)s) AND date BETWEEN %(first)s AND %(last)s
                                 AND days = ANY(%(d)s)""", day, day, s=full + near, d=list(STD_DAYS)),
    }
    out = {}
    for name, frame in frames.items():
        buffer = io.BytesIO()
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), buffer, compression="zstd")
        out[name] = buffer.tell() / max(len(frame), 1)
    out["vsurfd"] = out["stdopd"]                # same shape of row
    return out


def probe(db, data_dir: Path) -> dict:
    names = current_secids(db)
    print(names.to_string(index=False))
    table = universe(db)
    full = names["secid"].tolist()
    rates = None
    years = {}
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        near = sorted(set(table.loc[table["year"] == year, "secid"]) - set(full))
        days = sample_days(db, year, full + near)
        counts = [day_counts(db, d, full, near) for d in days]
        if rates is None and year >= 2024:
            rates = bytes_per_row(db, full, near, days[0])
        trading = 252 if year < LAST_YEAR else int(len(pd.bdate_range(f"{year}-01-01", END)) * 0.97)
        years[year] = {"universe": len(near) + len(full), "sample_days": counts, "trading_days": trading}
        print(year, json.dumps(counts[-1] if counts else {}), flush=True)
    return {"current": names.assign(effect_date=names["effect_date"].astype(str)).to_dict("records"),
            "universe_rows": len(table), "universe_unique": int(table["secid"].nunique()), "years": years, "bytes_per_row": rates,
            "table": table}


def estimate(report: dict) -> pd.DataFrame:
    rows = []
    for year, info in report["years"].items():
        samples = info["sample_days"]
        for key in ("chain_full", "chain_near", "secprd", "stdopd", "vsurfd"):
            per_day = [(s[key]["rows"] if isinstance(s.get(key), dict) else s.get(key, 0)) for s in samples]
            mean = sum(per_day) / len(per_day) if per_day else 0
            rows.append({"year": int(year), "table": key, "rows": mean * info["trading_days"],
                         "gb": mean * info["trading_days"] * report["bytes_per_row"][key] / 1e9})
    return pd.DataFrame(rows)


# ── the download ──

def month_windows(first: pd.Timestamp, last: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """(first day, last day) of every calendar month from `first` to `last`, cut to those two days."""
    starts = pd.date_range(first.to_period("M").to_timestamp(), last, freq="MS")
    return [(max(start, first), min(start + pd.offsets.MonthEnd(0), last)) for start in starts]


def pull(db, path: Path, sql: str, first, last, counts_only: bool = False, **params) -> int | None:
    """One file. Skipped (None) if it exists; written beside it and renamed, so a half-written file never counts."""
    if path.exists():
        return None
    frame = query(db, sql, first, last, counts_only=counts_only, **params)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    os.replace(temporary, path)
    return len(frame)


def fetch(db, data_dir: Path, first_year: int, last_year: int) -> None:
    table = pd.read_parquet(data_dir / "universe.parquet")
    if first_year <= PRESAMPLE_END.year:                    # the file is outside the freeze: the frozen query must give it again
        key = lambda t: t[["secid", "year", "rank"]].astype("int64").sort_values(["year", "rank"]).reset_index(drop=True)
        if not key(universe(db)).equals(key(table)):
            raise ValueError("universe.parquet is not what the frozen universe query gives; nothing of the blind sample was pulled.")
    full = current_secids(db)["secid"].tolist()
    members = sorted(set(table.loc[table["year"].between(first_year, last_year), "secid"]) | set(full))
    meta = data_dir / "meta"
    meta.mkdir(exist_ok=True)
    for name, where in (("secnmd", f"WHERE effect_date <= '{END.date()}'"), ("securd", ""), ("opinfd", "")):
        path = meta / f"{name}.parquet"                     # who each secid is, its type, its exercise style
        if not path.exists():
            db.raw_sql(f"SELECT * FROM optionm.{name} {where}").to_parquet(path.with_name(path.name + ".tmp"), index=False)
            os.replace(path.with_name(path.name + ".tmp"), path)
    for year in range(FIRST_YEAR, LAST_YEAR + 1):          # option volume of every name: the universe rule, allowed for all years
        first, last = year_window(year)
        pull(db, data_dir / "opvold" / f"{year}.parquet",
             "SELECT secid, date, cp_flag, volume FROM optionm.opvold WHERE date BETWEEN %(first)s AND %(last)s", first, last,
             counts_only=True)                              # volume only: open interest of the blind years is a value

    near_sql = f"""SELECT {", ".join(CHAIN_COLUMNS)} FROM optionm.opprcd{{y}}
        WHERE secid = ANY(%(s)s) AND date BETWEEN %(first)s AND %(last)s AND exdate - date BETWEEN %(a)s AND %(b)s
          AND ABS(delta) BETWEEN %(d0)s AND %(d1)s"""
    full_sql = f"""SELECT {", ".join(CHAIN_COLUMNS)} FROM optionm.opprcd{{y}}
        WHERE secid = ANY(%(s)s) AND date BETWEEN %(first)s AND %(last)s AND exdate - date BETWEEN %(a)s AND %(b)s"""
    windows = [w for year in range(first_year, last_year + 1) for w in month_windows(*year_window(year))]
    if first_year <= PRESAMPLE_END.year:                    # the blind sample's last targets need the first weeks of 2008
        windows += month_windows(pd.Timestamp("2008-01-01"), pd.Timestamp("2008-02-29"))
    pulled = {}
    for first, last in windows:
        y, tag = first.year, f"{first:%Y-%m}"
        root = data_dir / "presample" if first_year <= PRESAMPLE_END.year else data_dir
        near = sorted(set(table.loc[table["year"] == y, "secid"]) - set(full))
        rows = {
            "secprd": pull(db, root / "secprd" / f"{tag}.parquet",
                           f"SELECT * FROM optionm.secprd{y} WHERE secid = ANY(%(s)s) AND date BETWEEN %(first)s AND %(last)s",
                           first, last, s=members),
            "stdopd": pull(db, root / "stdopd" / f"{tag}.parquet",
                           f"""SELECT * FROM optionm.stdopd{y} WHERE secid = ANY(%(s)s) AND date BETWEEN %(first)s AND %(last)s
                               AND days = ANY(%(d)s)""", first, last, s=members, d=list(STD_DAYS)),
        }
        if y <= last_year:                                   # the January-February 2008 months of a blind-sample pull need prices only
            rows["vsurfd"] = pull(db, root / "vsurfd" / f"{tag}.parquet",
                                  f"""SELECT * FROM optionm.vsurfd{y} WHERE secid = ANY(%(s)s) AND date BETWEEN %(first)s AND %(last)s
                                      AND days = %(d)s AND delta = ANY(%(deltas)s)""", first, last, s=members, d=SURFACE_DAYS,
                                  deltas=list(SURFACE_DELTAS))
            rows["chain_full"] = pull(db, root / "chain_full" / f"{tag}.parquet", full_sql.format(y=y), first, last, s=full,
                                      a=FULL_CHAIN_DTE[0], b=FULL_CHAIN_DTE[1])
            rows["chain_near"] = pull(db, root / "chain_near" / f"{tag}.parquet", near_sql.format(y=y), first, last, s=near,
                                      a=NEAR_CHAIN_DTE[0], b=NEAR_CHAIN_DTE[1], d0=NEAR_ABS_DELTA[0], d1=NEAR_ABS_DELTA[1])
        print(tag, json.dumps(rows), flush=True)
        pulled.update({f"{root.name}/{name}/{tag}.parquet": n for name, n in rows.items()})    # None: on disk from an earlier session
    if first_year <= PRESAMPLE_END.year:
        files = pulled                                      # the blind files are never reopened outside the run, so rows of kept files are unknown
    else:
        files = {str(f.relative_to(data_dir)): pq.ParquetFile(f).metadata.num_rows
                 for f in sorted(data_dir.rglob("*.parquet"))
                 if "presample" not in f.relative_to(data_dir).parts and not f.name.startswith("._")}   # ._: macOS metadata on exFAT
    manifest = {"pulled_at": datetime.datetime.now().isoformat(timespec="seconds"), "source": "WRDS optionm (IvyDB US)",
                "years": [first_year, last_year], "end": str(END.date()), "members": len(members),
                "files": files}
    (data_dir / f"manifest_{first_year}_{last_year}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Done: {len(manifest['files'])} files.")


def main():
    parser = argparse.ArgumentParser(description="OptionMetrics for the V8 universe")
    parser.add_argument("command", choices=["probe", "fetch"])
    parser.add_argument("--data-dir", required=True, help="Where the files go, e.g. <main checkout>/data/optionmetrics")
    parser.add_argument("--first-year", type=int, default=PRESAMPLE_END.year + 1)
    parser.add_argument("--last-year", type=int, default=LAST_YEAR)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / ".gitignore").write_text("# Licensed OptionMetrics data: never committed.\n*\n")
    import wrds                                   # imported here so the date rules can be tested without the package
    db = wrds.Connection(wrds_username=os.environ.get("WRDS_USERNAME", ""))
    try:
        if args.command == "probe":
            report = probe(db, data_dir)
            report.pop("table").to_parquet(data_dir / "universe.parquet", index=False)
            sizes = estimate(report)
            total = float(sizes["gb"].sum())
            report.update(estimate_by_table=sizes.groupby("table")[["rows", "gb"]].sum().to_dict("index"), total_gb=total,
                          free_gb=shutil.disk_usage(data_dir).free / 1e9, stop_gb=STOP_GB, at=datetime.datetime.now().isoformat(timespec="seconds"))
            (data_dir / "probe.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
            print(sizes.groupby("table")[["rows", "gb"]].sum().to_string(float_format=lambda v: f"{v:,.1f}"))
            print(f"Total about {total:.1f} GB; universe {report['universe_unique']} unique names. "
                  + ("STOP: over the limit." if total > STOP_GB else "Under the limit."))
        else:
            if args.first_year <= PRESAMPLE_END.year < args.last_year:
                raise SystemExit("Pull the blind sample (to 2007) and the later years in separate runs: they go to different folders.")
            fetch(db, data_dir, args.first_year, args.last_year)
    finally:
        db.close()


if __name__ == "__main__":
    main()
