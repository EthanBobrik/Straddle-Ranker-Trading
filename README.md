# straddle-trading

Implied volatility, realized volatility and single-stock straddles, studied on OptionMetrics (IvyDB US, through
WRDS) for about 1,000 US names from 1996 to April 2025.

This started as phase V8 of [SurfaceAlpha](../SurfaceAlpha), a deep-learning model of 14 liquid names whose
audits (V6, V7) found that the 30-day implied vol, not the network, carried the forecast. This repo takes that
claim to new data and then asks whether a model can choose which straddles to trade. The full write-up is
`reports/V8_Research_Report.md`; `python scripts/check_v8_report.py` checks every number in it against the saved
results in `runs/v8/`.

## Results in brief

- **Implied vol beats price history on years no one had seen.** On 1996-2007, run blind and once, HAR plus 30-day
  implied vol beats HAR in 38 of 38 folds (CONFIRMED), and it holds across about 550 names in 2008-2025.
- **Trading the vol forecast against implied vol loses after costs.**
- **A LightGBM ranker picks better straddles.** Its top fifth beats buying every straddle by about 4% of premium
  a month in two held-out periods (CONFIRMED twice), and its rank IC was above zero in all 28 years of a
  sequential walk-forward.
- **The book itself does not make a reliable profit.** After medium costs no long, short or long-short book
  clears zero, across 88 variants: cheaper hedging, tight-spread names, 60-day straddles, other scores and books.
  Costs and monthly noise (an sd of about 20% of premium) are the limit, not the ranking.
- **The one lead:** hedged with a short SPY straddle, the ranked book of tight-spread names earns +3.9% a month
  (t 3.15) on 2008-2025, but nothing from 2018 on. Earnings dates from I/B/E/S do not improve the ranking.

## Data

OptionMetrics and I/B/E/S are licensed through WRDS. The data, every file that holds it (`*.parquet`) and the
models trained on it (`runs/v8_models/`) stay local and are git-ignored; `runs/v8/` keeps aggregate results only.
The pulls run in a separate environment with the `wrds` package (pandas 2):

```bash
WRDS_USERNAME=<username> ~/.venvs/wrds/bin/python scripts/fetch_optionmetrics.py fetch --data-dir <data dir>
WRDS_USERNAME=<username> ~/.venvs/wrds/bin/python scripts/fetch_earnings.py fetch --data-dir <data dir>
```

Nothing dated after 2025-04-22 is pulled or used: that window was SurfaceAlpha's holdout and is spent.

## Rules this repo keeps

Claims were written down before the data that tests them was read, and each held-out run happens once.
The registrations, freezes and every run are in `runs/v8/ledger.json`. Marker files beside the data refuse a
second run of a spent test, and the registered code is checked by hash, so the files listed in
`runs/v8/registration_longvol.json` and `runs/v8/presample_freeze.json` must not change. That is also why the
package keeps SurfaceAlpha's name (`src/volregime/`) and layout: the hashes are recorded by path.
Everything after the registered tests (sections 6.7 to 6.11 of the report) is exploratory and labelled so.

## Setup and tests

```bash
python -m venv ~/.venvs/surfacealpha && ~/.venvs/surfacealpha/bin/pip install -e ".[dev]"
PYTHONPATH=src ~/.venvs/surfacealpha/bin/python -m pytest
```

## Reproducing

See section 8 of `reports/V8_Research_Report.md`; every script takes `--om-dir <data dir>`.
The spent runs (the blind test, the long-only test and confirmation, the cost study) refuse to run again.
