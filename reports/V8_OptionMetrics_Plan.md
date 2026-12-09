# V8: OptionMetrics download plan

Status (2026-12-08): steps 0 to 12 done (step 8: a sequential walk-forward 1998-2025 with short books, `scripts/longvol_walkforward.py`; step 9: cheaper hedging and tight-spread names, `scripts/cost_study.py`; step 10: an open exploration of tenors, scores and books, `scripts/explore_v8.py`; step 11: a short SPY straddle as a hedge and risk sizing, `scripts/dispersion.py`; step 12: I/B/E/S earnings dates, `scripts/fetch_earnings.py` and `scripts/earnings_v8.py`); the results are written up in `reports/V8_Research_Report.md`.
Step 7 (long-only straddles and new tabular models, `scripts/longvol.py`) was added after step 6 at the
user's request; its plan and registration are in the report and `runs/v8/registration_longvol.json`.
- Step 0: `runs/v8/preregistration_presample.json`, hashed into `runs/v8/ledger.json`, after two rounds of review.
- Step 1: the size probe estimated 7.9 GB; the universe has 1,046 names over 1996-2025.
- Step 2: 2008 to 2025-04-22 is downloaded (7.9 GB, 1,074 files, 234 million rows), plus option volume for
  1996-2007. One slip, open interest of 1996-2007 pulled with the volume, was deleted unopened and is in the ledger.
- Step 3: `src/volregime/data/optionmetrics.py`, with tests.
- Step 4: `runs/v8/bridge.json`. OptionMetrics' 30-day implied vol differs from the development source's by
  +0.0035 in logs on average, correlation 0.9975, over 48,777 name-days; the registered gate passes.
- Step 5: `scripts/presample_run.py`, reviewed twice before the freeze. Rehearsed on 2008-2017 (seen years: G1
  CONFIRMED, G2 NOT CONFIRMED), bridge rerun, code frozen (`runs/v8/presample_freeze.json`, 59 files), 1996-2007
  pulled (724 files), run once (`runs/v8/presample_result.json`): 38 folds, 539 securities, 446,223 scored rows.
  G1 CONFIRMED: gain +0.055 (se 0.004), better in 38 of 38 folds, Holm p < 0.0001.
  G2 NOT CONFIRMED: gain +0.015 (se 0.011), Holm p 0.22, 20 of 38 folds; negative in the second half (-0.006).
- Step 6: `scripts/breadth_trade.py`, reviewed once before the trade ran (a spin-off fix and four small ones). Seen years,
  so neither part is a blind test.
  - Breadth (`runs/v8/breadth_2008_2025.json`): 59 folds, 2010-06 to 2025-03, 556 securities, 722,570 scored rows.
    G1 CONFIRMED: gain +0.095, 59 of 59 folds. G2 CONFIRMED, just: gain +0.037, Holm p 0.042, 34 of 59 folds
    (+0.020 without its largest fold). The 541 names other than the development ones give the same outcomes.
    G2 failed the blind test, so this seen-years pass is weak evidence for it.
  - Trade (`runs/v8/trade_2008_2025.json`): 595,667 hedged straddles on 554 names, costs from each straddle's own
    quoted spread (median half-spread 2.6% of premium). Primary book (har_iv+static, cross-section, medium costs):
    -5.2% of premium per cohort, t -29.9, negative in every year. The gap's rank IC is 0.036 against a break-even
    of 0.22-0.24 at medium costs, and the price-only HAR ranks slightly better (0.047; difference -0.011, p 0.03).
    Selling every straddle earns +2.5% of premium before costs and nothing after the low cost level (-0.2%).
    The names outside the development set give the same picture (rank IC 0.038, -5.2% at medium).

## What WRDS can and cannot give this project

| Fact | Source |
|---|---|
| IvyDB US on WRDS runs 1996-01-02 to 2025-08-29 for options and prices | `max(date)` on the 2025 tables, this account |
| The full option chain (`opprcd`) is 4.3 billion rows, 1.2 TB; 381 million rows in 2024 alone | `pg_class` estimates, `optionm_all` |
| The standardized table (`stdopd`) holds at-the-money-forward IV at 10, 30, 60, 91 … 730 days | sample rows; reference manual v5.0 p. 25 |
| About 5,700 underlyings have standardized options on a 2024 day | `count(distinct secid)` on 2024-06-03 |
| Missing implied vol and Greeks arrive as NULL, not −99.99 | sample rows (deep in-the-money SPY calls) |
| Strike is stored × 1000; open interest on day t is the count at the end of t−1 (after 2000-11-28) | reference manual v5.0 p. 19 |
| Each security has a permanent `secid`; tickers are reused (SPY maps to 4 secids, META to 3) | `secnmd` rows for the 14 names |

**The data after the development cut-off cannot be used.** 2025-04-23 to 2025-08-29 sits inside the spent
first holdout (V7 report §1.1, `runs/v7/preregistration.json`). The download asks for nothing after
2025-04-22, so those rows never reach the disk.

**What is new, then, is the past and the breadth.** The project's option data starts in 2008, and no
forecast was scored before the first earlier window (2010-04). OptionMetrics adds:

1. **1996 to 2007, never seen.** A true blind test of the V7 claims, if it is pre-registered before the
   rows are pulled. It is the only blind test WRDS can give.
2. **Other names.** Every optioned US stock and ETF, including the ones that were delisted, so a universe
   can be chosen without hindsight.
3. **A third implied-vol source and real quotes**, for the bridge check and for per-name trading costs.

## Rules fixed before anything is pulled

- **No date after 2025-04-22** is queried. The download script asserts this on every query.
- **The pre-2008 test is pre-registered first, and its code is frozen before its data are pulled.** A file
  `runs/v8/preregistration_presample.json` names the claims, the folds, the deciding rule and its power, and
  its hash goes in the ledger. The run code is then written and rehearsed on 2008-2017, and its hashes go in
  `runs/v8/presample_freeze.json`. The download script refuses any pre-2008 value until both exist and no frozen
  file has changed. Until then only volume (for the universe rule) and row counts are read from those years.
- **A separate data folder**, `data/optionmetrics/`. Nothing is written into the existing `raw/` folders:
  the V7 freeze hashes them, and `fetch_options` silently skips files that already exist.
- **A manifest** records the pull date, the WRDS table names and row counts, because OptionMetrics has
  restated history before (v5.0, 2020).
- **The data stays local.** It is licensed; `data/*/raw/` is already git-ignored.

## The universe

Point in time, so that no name is chosen with hindsight: **for each calendar year, the N underlyings
(common stocks and ETFs, no indices) with the most option volume over the year before**, from the
`opvold` table, plus the 14 current names wherever they existed. The size N is your choice:

| N | What it gives | Rough unique names, 1996–2025 |
|---|---|---|
| 14 only | The pre-2008 test on the same names; QQQ and IWM back in the bridge check | 14 |
| **200 (recommended)** | Breadth for the forecast tests and the straddle ranking, at a size the download handles in hours | to be counted; perhaps 500–800 |
| 500 | Closer to the "few hundred liquid names" the V8 research named | perhaps 1,200–1,800 |

The probe in step 1 counts the real number before anything large is pulled.

## What is pulled, by table

All queries filter on `secid` (indexed) and `date <= '2025-04-22'`.

| Table | Rows kept | Why | Rough size |
|---|---|---|---|
| `secnmd`, `securd`, `opinfd` | all | secid ↔ ticker over time, ETF/stock type, exercise style | under 100 MB |
| `opvold` | all names, all dates | the universe rule (daily option volume per underlying) | 81 M rows; under 1 GB as parquet |
| `secprd` | universe | open, high, low, unadjusted close, volume, split factor, total return: spot, the target, the range proxy | small |
| `stdopd` | universe; days 10, 30, 60, 91 | 30-day and 10-day implied vol, term slope, without rebuilding a surface | small |
| `vsurfd` | universe; 30 days; deltas ±25 and 50 | skew and butterfly | small (6% of the grid) |
| `opprcd` | the 14 names; expiry 1 to 200 days; all strikes | the full pipeline: surface, 7-day IV from weeklies, flow features, the straddle | perhaps 30–80 M rows; checked in step 1 |
| `opprcd` | other universe names; expiry 13 to 67 days; abs(delta) 0.3–0.7 | 30-day implied vol by the project's own function, straddle quotes and per-name costs | checked in step 1 |

Left out on purpose: the rest of the chain for other names (hundreds of GB), the full volatility surface
(10 billion rows), dividends and the zero curve (the repo re-solves straddle vol without them), and the
historical-vol table (the repo computes realized vol itself).

## Steps

Each WRDS step is one connection, so one Duo approval.

0. **Pre-register the pre-2008 test.**
   - Claims: G1 (implied vol plus HAR beats level-adjusted HAR-RV at 21 days) and G2 (the level constant).
     H1 (earnings flags at 5 days) only if earnings dates before 2008 can be had.
   - Rule: the V7 three-fold rule cannot apply to 48 folds. The rule is fixed here instead: fixed-b
     Diebold-Mariano on the fold means, Holm over the claims.
   - Power: computed from the development folds before the run, as in V7 §2.2.
   - Ledger entry.
1. **Probe (one Duo push).**
   - The universe for the chosen N.
   - Row counts per table and year for it.
   - How NULLs, the split factor and `expiry_indicator` look in old years.
   - Stops and reports if the total exceeds 50 GB. The SSD has 218 GB free.
2. **Download, 2008 to 2025-04-22 only (one Duo push, long).**
   - `scripts/fetch_optionmetrics.py`, run with the `~/.venvs/wrds` environment.
   - Chunked by secid and year, writing parquet per table per year. A chunk already on disk is skipped,
     so a dropped connection resumes with a new push.
3. **Adapter (no WRDS).**
   - `src/volregime/data/optionmetrics.py` maps rows to the existing `OPTION_CHAIN_SCHEMA`: strike ÷ 1000,
     `cp_flag` to C/P, NULL kept as NaN, secid to a ticker valid on that date.
   - It also writes the underlying file with the unadjusted close and per-date split ratios.
   - Volume and open interest go to a second file in the shape `probe_flow` reads, with `type` set to
     'call'/'put'. The flow code tests `type == "call"`, so 'C' would silently count every contract as a put.
   - Tests: unit conversions, the ticker mapping (META), the date guard (deleting later rows changes
     nothing earlier), and NULL Greeks staying out of `net_gamma`.
4. **Bridge check (development data only).**
   - `log_iv21` from OptionMetrics against Dubach and DoltHub, over the V7 bridge quarter and then the
     whole development period.
   - Same rule as V7: mean difference within 0.03 in logs.
   - Also checks whether OptionMetrics' 15:59 quote time against the 16:00 close moves it.
5. **The pre-2008 run, once.** Freeze the run code (after a rehearsal on 2008-2017), then pull the
   1996-2007 rows (one Duo push), then run. The rule is the registered one: a t-test over fold gains, Holm over
   G1 and G2, and a gain that must survive dropping its best fold.
6. **Breadth, then the trade** on 2008 to 2025-04-22.
   - These names are new, but the dates are not, so the results are labelled "unseen names, seen years",
     not a blind test.
   - Then the straddle ranking against the break-even band, with costs taken from each name's quoted spread.

## What your approval covers

- Steps 0 to 4.
- The WRDS queries in the table above.
- New files under `data/optionmetrics/`, `runs/v8/`, `scripts/` and `src/volregime/data/`, with tests.

Step 5 (the one blind run) and step 6 each get their own go-ahead. Nothing is committed or pushed.

## Not checked

- The real row counts for the universe; step 1 measures them.
- Whether old years carry `expiry_indicator`, the split factor, and the same NULL convention.
- Whether yfinance has earnings dates before 2008.
- The current IvyDB 7.0 manual; the one read is v5.0 (2021).
