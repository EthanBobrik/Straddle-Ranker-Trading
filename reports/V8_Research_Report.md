# V8: OptionMetrics, a blind test, breadth, and long-only straddles

V8 replaced the project's lost option source with OptionMetrics (IvyDB US, through WRDS) and used it three
ways: a blind test of the V7 forecast claims on 1996-2007, the same claims and a straddle trade across about
200 names a year on 2008-2025, and a long-only straddle book with new models, registered before its test.
Every number below is read from a file in `runs/v8/`; `scripts/check_v8_report.py` checks them.

## 1. Results in brief

- **Implied vol beats price history, on years no one had seen.** On 1996-2007 the claim that HAR plus the
  30-day implied vol beats HAR (G1) was CONFIRMED: a QLIKE gain of 0.0551 (se 0.0039), better in 38 of 38
  folds. The level constant (G2) was NOT CONFIRMED (gain 0.0148, Holm p 0.223).
- **Across ~550 names, 2008-2025, both claims hold, G2 only just** (G1 gain 0.0952 in 59 of 59 folds;
  G2 gain 0.0371, Holm p 0.042). These years were seen before, so this is breadth, not a blind test.
- **Trading the vol forecast against implied vol does not pay.** A long/short straddle book loses
  −5.2% of premium a month at medium costs; its ranking skill (rank IC 0.036) is far below the 0.24 needed.
- **A long-only book of model-chosen straddles beats buying every straddle, but does not make money.**
  The new LightGBM straddle ranker picks straddles that beat the average straddle by +4.0% of premium a
  month on 2017-2025 (t 3.7) and +3.9% on 1996-2007 (t 4.5): T2 CONFIRMED twice. After medium costs the
  book itself earns +0.4% and +1.8% a month, not significantly above zero (T1 NOT CONFIRMED twice).
- **The new tabular vol model does not beat HAR plus implied vol** (F1 NOT CONFIRMED in both periods).
- **Run year by year, 1998-2025, with yearly retraining, the ranker sorts straddles on both sides:** its top
  fifth beats buying everything by +3.5% a month (t 6.4) and selling its bottom fifth beats selling
  everything by +3.3% (t 7.4). After medium costs neither the long, the short nor the long-short
  book earns a significant return.
- **Cheaper costs and an open search do not change that.** Hedging less often or on a delta band, buying only
  tight-spread names (section 6.8), 60-day straddles, other scores and other books (section 6.9): none of the
  88 books earns significantly more than zero. The ranking itself held up in every variant.
- **Hedging the market's volatility with a short SPY straddle gives the most promising lead, not a result.**
  The vega-hedged top fifth of tight-spread names earns +3.9% a month (t 3.15, section 6.10), and the gain is
  the ranking's: the same hedge on every straddle earns nothing much. But it earned nothing from 2018 on, and
  after more than a hundred tries t 3.15 is at the bar. Earnings dates from I/B/E/S (section 6.11) do not
  improve the ranking.

## 2. Data and rules

- **Source.** OptionMetrics IvyDB US through WRDS: prices and returns (`secprd`), standardized at-the-money
  implied vols (`stdopd`), the 30-day vol surface (`vsurfd`), option volume (`opvold`) and option quotes
  (`opprcd`): the full chain for the 14 project names, 13-67 days and |delta| 0.30-0.70 for the rest.
- **Universe.** Each year, the 200 optioned stocks and ETFs with the most option volume the year before,
  keyed by OptionMetrics' permanent `secid` (tickers are reused).
- **No data after 2025-04-22** was queried: later dates belong to the first holdout, which is spent.
- **The data is licensed and stays local.** Raw files are under `data/optionmetrics/` (git-ignored); any
  file holding quotes or per-row values (`*.parquet`) and the trained models (`runs/v8_models/`) are
  git-ignored. The JSON results hold only aggregates.
- **The ledger** (`runs/v8/ledger.json`) records every registration, freeze, run and failed start.

**Bridge to the development data.** OptionMetrics' 30-day implied vol differs from the source the project was
developed on by +0.0035 in logs on average, correlation 0.9975, over 48,777 name-days; the registered gate
(at most 0.10 apart, correlation at least 0.90) passes. Built by the project's own function from the option
rows, the difference is −0.0039 (correlation 0.9987).

## 3. The blind test, 1996-2007

Registered in `runs/v8/preregistration_presample.json` before the rows were pulled; the run code was frozen
(`runs/v8/presample_freeze.json`) and run once (`runs/v8/presample_result.json`).

| Claim | Gain (se) | Folds better | Holm p | Outcome |
|---|---|---|---|---|
| G1: HAR + implied vol + level constant vs HAR + level constant | 0.0551 (0.0039) | 38 of 38 | < 0.0001 | CONFIRMED |
| G2: HAR + implied vol with vs without its level constant | 0.0148 (0.0112) | 20 of 38 | 0.223 | NOT CONFIRMED |

- 38 folds from 1998-06-25 to 2007-12-31; 539 securities and 446,223 scored rows.
- G1 holds in both halves and without its best fold. G2's gain is 0.0355 in the first half and −0.0059 in
  the second; its registered power was low (25 to 36%), so this is a failure to confirm, not evidence against.
- The 11 current names that existed then, and the project's own implied vol from the option rows, give the
  same outcomes. That own implied vol is missing on 29.2% of member days before 2008, against 1.1% for
  OptionMetrics' standardized one, which is why the registration decided on the latter.

## 4. Breadth, 2008 to 2025-04-22

The blind run's scoring on the whole universe (`runs/v8/breadth_2008_2025.json`): 59 folds, 556 securities,
722,570 scored rows.

| Claim | Gain | Folds better | Holm p | Outcome |
|---|---|---|---|---|
| G1 | 0.0952 | 59 of 59 | 0.0001 | CONFIRMED |
| G2 | 0.0371 | 34 of 59 | 0.042 | CONFIRMED |

Without its largest fold G2's gain is 0.0199. The names outside the 14 the project was developed on give
the same outcomes. G2 failed the blind test, so this seen-years pass is weak evidence for it.

## 5. The long/short straddle trade, 2008-2025

Each forecast day, the next day's ~30-day at-the-money straddle at OptionMetrics' closing quotes, hedged
daily to expiry (`runs/v8/trade_2008_2025.json`): 595,667 straddles on 554 names. A spin-off day breaks the
split-adjusted price path, so no straddle is held across one (362 such days).

- The book that buys the names whose forecast is furthest above implied vol and sells the furthest below
  loses −5.2% of premium per day's trades at medium costs (t −29.9), and loses in every year.
- Its rank IC is 0.036. Breaking even at medium costs needs 0.24 (0.22 on the noise path); price history
  alone ranks slightly better (0.047).
- Selling every straddle earns +2.5% of premium before costs and nothing after the low cost level (−0.2%).

## 6. Long-only straddles and new models

### 6.1 What long-only changes

Buying straddles pays the variance premium instead of collecting it, so the average straddle bought loses
money: the book must pick straddles that beat the average by more than the costs. The literature puts most of
these anomalies' profit in the short leg. A long-only book is also long vega: market-wide vol spikes move it
more than any choice of names does (its beta to buying every straddle is 0.92 on 2017-2025).

### 6.2 Design, fixed before any data was looked at

- **Data budget.** Develop on 2008-2016 (code that cannot read past 2016-12-31), test once on 2017-01-03 to
  2025-04-22 (held out from fitting, but its aggregate trade results were seen in section 5), confirm once
  on 1996-2007 (no straddle P&L had ever been computed there).
- **The book.** Each month, on the last trading day on or before the third Friday, score every member; the
  next day buy the straddles of the top fifth, equal weights, hedge every 5 closes, hold to expiry. Medium
  costs: half the quoted half-spread and 7 bps per hedge trade. Benchmark: buy every straddle.
- **Models** (`scripts/longvol.py`, saved to `runs/v8_models/`): a straddle ranker (LightGBM and ridge on
  each day's percentile ranks of 22 features; target = the trade's net return minus that day's mean) and a
  vol model (LightGBM on the features plus SPY's realised vol, against HAR plus implied vol; both with their
  QLIKE level constant). Features: HAR terms, implied vol, 21- and 252-day historical minus implied vol,
  term slope, skew, fly, idiosyncratic vol, Amihud illiquidity, size, 1- and 12-month return, option volume,
  its surprise, put/call volume, option over stock volume, and the straddle's quoted spread.
- **The one data-driven choice:** the LightGBM ranker is the score unless its walk-forward rank IC is below
  that of 252-day historical minus implied vol.

### 6.3 Development, 2008-2016

Yearly walk-forward folds testing 2011-2016, 71 monthly cohorts (`runs/v8/longvol_dev.json`).

- Rank IC: LightGBM ranker 0.075, ridge 0.041, historical minus implied 0.021, vol-model gap 0.007. The
  LightGBM ranker became the score.
- The book earned +3.7% of premium a month at medium costs (t 1.4); buying everything −0.6%; the
  difference +4.3% (t 3.5).
- The vol model had a QLIKE of −3.884 against −3.896 for HAR plus implied vol (lower is better).

### 6.4 Registration

`runs/v8/registration_longvol.json`, its hash in the ledger, with the code and model files it hashes. Three
claims, one-sided, Holm over the three, the same rule in both periods:

- **T2 (primary):** the book's mean monthly net return minus buying every straddle's is above zero.
- **T1:** the book's mean monthly net return is above zero.
- **F1:** the LightGBM vol model has a lower QLIKE than HAR plus implied vol.

With 98 test cohorts, the smallest mean the test could detect with 80% power was about 2.6% for T2 and 5.6%
for T1 (at a 5% level; 3.1% and 6.7% at 5%/3).

### 6.5 Test (2017-2025) and confirmation (1996-2007), each run once

| | 2017-2025 test | 1996-2007 confirmation |
|---|---|---|
| Monthly cohorts | 98 | 141 |
| Straddles traded | 17,920 | 14,215 |
| Buy every straddle, per month | −3.6% | −2.1% |
| The book, per month | +0.4% | +1.8% |
| **T2: book minus buying everything** | **+4.0% (t 3.7), CONFIRMED** | **+3.9% (t 4.5), CONFIRMED** |
| T1: book above zero | +0.4% (t 0.2), NOT CONFIRMED | +1.8% (t 1.0), NOT CONFIRMED |
| F1: QLIKE gain of the vol model | −0.0102 (t −1.6), NOT CONFIRMED | −0.0156 (t −4.5), NOT CONFIRMED |

(`runs/v8/longvol_test.json`, `runs/v8/longvol_confirm.json`.)

### 6.6 What the reported numbers add

- **Costs decide T1.** Before costs the book earns +3.4% a month on 2017-2025 and +4.9% on 1996-2007; at the
  low cost level +1.3% and +2.7%. Its spread costs 1.9% of premium and its hedge 1.1% at medium costs.
- **The ranker is what works.** The classic signal (252-day historical minus implied vol) beats buying
  everything only on 1996-2007 (+2.7%), not on 2017-2025 (−0.4%); the vol-model gap does neither. The ridge
  ranker beats buying everything by +2.0% and +1.7%.
- **Hedging weekly matters.** Hedged daily, the same book loses −2.4% a month on 2017-2025 and buying
  everything −5.8%. Part of the difference is the hedge cost; the rest is how prices moved between
  rebalances, which the design fixed in advance but cannot be expected to repeat.
- **One month does not make the result.** Without the February 2020 cohort, the book's lead over buying
  everything on 2017-2025 is +3.9% (t 3.6).
- **By year, 2017-2025,** the book was below zero in 2019, 2020, 2021 and 2023, and above buying everything
  in every year. In 1996-2007 its gain came in 1996-2001 (+6.2% a month); in 2002-2007 the book
  lost −2.3% a month while still beating buying everything by +3.2%.
- **Coverage.** On 2017-2025, 1,144 of 19,064 member signals had no straddle or price path; on 1996-2007,
  12,247 of 26,462, since many names then had no quotes near the money.

### 6.7 Sequential walk-forward, 1998-2025, with short books

The registered runs scored two separate periods, one of them backwards in time. To see how the design would
have run live, `scripts/longvol_walkforward.py` reads both pulls as one timeline and, each year from 1998,
refits the ranker and the vol model on every label that ended before that year, then trades that year's
monthly cohorts (`runs/v8/longvol_walkforward.json`). Tree counts, and the choice between the LightGBM ranker
and 252-day historical minus implied vol, come only from earlier folds; the ranker was chosen in every year
but 1999 and 2002. Short books were added: sell the bottom fifth of the ranker, sell every straddle, and a
long-short book with half the weight on each side. All years here have been seen, so this is how the design
would have run, not a new test.

326 monthly cohorts, 1,004 names, the LightGBM ranker, medium costs, mean per month (share of premium):

| Book | 1998-2025 | 1998-2007 | 2008-2016 | 2017-2025 |
|---|---|---|---|---|
| Buy every straddle | −2.8% (t −2.5) | −2.8% | −2.2% | −3.6% |
| Long the top fifth | +0.7% (t 0.5) | −0.1% | +1.9% | +0.3% |
| Sell every straddle | −3.6% (t −3.1) | −3.5% | −3.5% | −3.8% |
| Sell the bottom fifth | −0.3% (t −0.2) | +0.6% | −0.7% | −0.9% |
| Long-short (half each) | +0.2% (t 0.5) | +0.2% | +0.6% | −0.3% |
| Top fifth minus buying everything | +3.5% (t 6.4) | +2.6% (t 2.8) | +4.1% (t 4.6) | +3.9% (t 3.9) |
| Bottom fifth sold minus selling everything | +3.3% (t 7.4) | +4.0% (t 5.4) | +2.8% (t 4.0) | +3.0% (t 3.4) |

- **The ranking holds up in every stretch, on both sides.** Its rank IC was positive in all 28 years
  (lowest 0.013 in 2001); 252-day historical minus implied vol was below zero in 3 years. The top
  fifth beat buying everything in 25 of 28 years.
- **Costs still decide every book.** Before costs, long the top fifth earns +3.5% a month, selling the
  bottom fifth +3.9% and long-short +3.7%; at the low cost level +1.7%, +1.0% and +1.3%; at medium
  costs the numbers in the table, none significantly above zero.
- **With a weekly hedge the variance premium nearly disappears.** Before costs, buying every straddle earns
  +0.4% a month and selling every straddle −0.4%, against +2.5% for sellers with the daily hedge of
  section 5. So the short books start without the premium they are usually sold for; a daily-hedged
  walk-forward was not run.
- **Selling carries the crash risk.** The short book's worst cohort, July 2011, lost 142.2% of premium; without
  the September-October 2008 and February 2020 cohorts it earns +0.2% a month.
- **The tabular vol model does not beat HAR plus implied vol here either:** a QLIKE gain of −0.0041
  (t −1.9) over 1998-2025.

### 6.8 Cheaper costs: hedging less often, delta bands, tight-spread names

At medium costs about two thirds of the long book's cost is the option spread and one third the hedge.
`scripts/cost_study.py` kept the walk-forward's picks (checked against its saved cohorts) and re-priced every
straddle under six hedges, on all names or only the tighter half of each day by the straddle's quoted spread on
the signal day. The design (12 variants, Holm over 12) was written down before the run
(`runs/v8/registration_costs.json`); every year had been seen, so it is exploratory
(`runs/v8/cost_study.json`).

Long top fifth, mean per month (share of premium):

| Hedge | No costs | Medium, all names | Medium, tight half | Monthly sd, all names |
|---|---|---|---|---|
| Every close | +1.3% | −2.9% (t −3.4) | −1.6% (t −1.7) | 13.7% |
| Every 5 closes (weekly) | +3.5% | +0.7% (t 0.5) | +1.6% (t 1.2) | 20.9% |
| Every 10 closes | +2.3% | −0.1% (t −0.1) | −0.0% (t −0.0) | 24.7% |
| Every 21 closes | +2.1% | −0.1% (t −0.0) | +0.7% (t 0.3) | 34.6% |
| Band 0.10 | +1.2% | −2.7% (t −3.1) | −1.4% (t −1.5) | 13.8% |
| Band 0.20 | +1.2% | −2.2% (t −2.5) | −1.2% (t −1.2) | 14.2% |

- **0 of 12 variants** earn significantly more than zero.
- **Hedging less often saves the hedge cost but loses about as much before costs, and the book gets far
  riskier:** hedged every 21 closes, the tight-half book's worst cohort −77.0%. A delta band of 0.10 or 0.20
  rebalances nearly every day, because an at-the-money straddle's delta moves fast near expiry.
- **Weekly is the best of the six,** partly because the ranker was trained on weekly-hedged returns.
- **Keeping only tight-spread names helps** under five of the six hedges, by 0.4 to 1.3 points, never enough to
  be significant.
- **The ranking survives every hedge:** the top fifth beats buying everything by
  +2.4% to +4.5% a month (t 3.4 to 7.0).

### 6.9 Open exploration: tenor, score, book and break-even spread

The last study (`scripts/explore_v8.py`, `runs/v8/explore.json`) was not registered. It rebuilt the walk-forward
(the 30-day rebuild matches section 6.7 exactly) for 30- and 60-day straddles; a 45-day straddle does not exist
on the signal days (monthly expiries are 4 or 5 weeks apart), and the pulled option rows stop at 67 days, so 90
was not possible. Four scores: the walk-forward ranker; the same ranker trained only on the last 4 years; the
mean of its ranks and the ridge ranker's; and a LightGBM model of the net return itself, whose book buys every
straddle it predicts to make money. Six books on all names and on the tight half. Returns are scaled to one
month (60-day straddles: half of each cohort's return). 76 books in all; a book had to reach t ≥ 3 or survive
Holm over the 76 to count.

Rank IC of each model, mean over the 28 folds (years above zero):

| Model | 30 days | 60 days |
|---|---|---|
| Ranker, all earlier years | 0.087 (28 of 28 years) | 0.089 (27 of 28 years) |
| Ranker, last 4 years only | 0.077 (27 of 28 years) | 0.063 (27 of 28 years) |
| Model of the net return | 0.086 (28 of 28 years) | 0.090 (28 of 28 years) |

Selected books, LightGBM ranker unless stated, medium costs, mean per month (t) and monthly sd:

| Book | 30 days | sd | 60 days | sd |
|---|---|---|---|---|
| Top tenth | +1.7% (t 1.2) | 23.1% | −0.7% (t −0.9) | 10.0% |
| Top fifth | +0.7% (t 0.5) | 20.9% | −0.9% (t −1.2) | 9.1% |
| Top third | +0.0% (t 0.0) | 20.6% | −1.1% (t −1.5) | 9.0% |
| Top fifth, tight half | +1.6% (t 1.2) | 23.0% | −1.0% (t −1.2) | 11.5% |
| Predicted to make money, tight half | +2.4% (t 1.4) | 28.8% | −0.1% (t −0.1) | 13.0% |
| Sell the bottom fifth, tight half | +1.0% (t 0.7) | 26.1% | +2.3% (t 2.7) | 13.1% |
| Long-short, tight half | +1.3% (t 2.2) | 11.1% | +0.6% (t 2.0) | 5.9% |
| Buy every straddle | −2.8% (t −2.5) | 19.3% | −2.2% (t −3.3) | 9.2% |

- **76 books, 0 cleared** the bar. The best, selling the bottom fifth of tight-half 60-day straddles, reached
  t 2.67, Holm p 0.29, with a worst cohort −82.3%: about what the best of this many tries reaches by chance.
- **The signal is the stable part.** Every model ranks straddles above zero in nearly every year, at both
  tenors. Using all earlier years beats a 4-year window; averaging with ridge adds nothing.
- **Longer straddles cut costs, but the long side loses its edge.** Costs fall from
  2.8% of premium a month at 30 days to 1.1% at 60 days, but the 60-day top fifth earns before costs +0.2% a month:
  buying every 60-day straddle earns −0.9%, a larger variance premium than at 30 days. That favors the short
  side, and the short side brings the crash months.
- **The best long book is not held back by costs alone.** The tight-half top fifth breaks even at
  1.14 times the quoted half-spread (hedge at 7 bps), so it is positive on average even when paying the quoted
  spread. What keeps it from being significant is noise: a monthly sd of about 23% of premium means a +1.6%
  edge needs decades of months to tell apart from zero.

### 6.10 Hedging the market's volatility with SPY, and sizing by risk

Most of a straddle book's monthly swing is shared: when the market's volatility jumps or collapses, every straddle
moves with it. `scripts/dispersion.py` (exploratory, `runs/v8/dispersion.json`) adds a short 30-day SPY straddle to
the ranker's top fifth, bought and hedged like the others. SPY's quoted spread is a fraction of a single stock's.
The hedge ratio is either the slope of the book on the SPY straddle over cohorts that had already expired, or
vega-matched: about 0.45 SPY straddles per unit of the book's premium. It also tries sizing each straddle by
1 / the sd of the name's past straddle returns. The control is the same hedge on a book that buys every straddle
(a plain dispersion trade, no ranking). SPY options are on disk from 2005. Every book is scored on the same
206 monthly cohorts from 2008, at medium costs, mean per month (t), per unit of the long book's premium.

| Book | All names | Tight half | Monthly sd, tight half |
|---|---|---|---|
| Top fifth, no hedge | +1.2% (t 0.69) | +1.9% (t 1.07) | 22.8% |
| Top fifth, SPY beta hedge | +2.0% (t 1.51) | +2.7% (t 1.90) | 18.5% |
| Top fifth, SPY vega hedge | +3.0% (t 2.75) | +3.9% (t 3.15) | 16.5% |
| Top fifth sized by risk, SPY vega hedge | +2.8% (t 2.53) | +3.8% (t 3.09) | 16.9% |
| Every straddle, SPY vega hedge (no ranking) | −1.1% (t −1.28) | +0.4% (t 0.48) | 13.9% |

- **The first books past t 3,** the vega-hedged top fifth on tight-spread names. The hedge cuts the all-names
  book's monthly sd from 21.9% to 15.4% and adds part of the premium for selling index
  volatility. Selling the SPY straddle alone earns +2.3% a month (t 0.8, worst cohort −275.7%).
- **The gain is the ranking's, not a plain dispersion trade's.** With no ranking the same hedge earns
  nothing much; the ranked book beats it by +4.1% a month (t 6.1), about as much as without the hedge.
- **It is not robust over time.** The tight-half vega book earns +7.0% a month in 2008-2012, +7.2% in 2013-2017 and −0.6% in 2018-2025. Its
  worst cohort, January 2018, lost 47.3% when volatility spiked that February.
- **Sizing by risk does not help;** it trails equal premium in every hedge.
- With 18 books here and more than a hundred tried on the same years before, t 3.15 is at the bar, not past it.
  Of everything tried, this is the most promising lead.

### 6.11 Earnings dates

An earnings announcement inside a straddle's life is the largest known driver of single-stock straddle returns, and
none of the ranker's features says when one is due. `scripts/fetch_earnings.py` pulled the quarterly EPS
announcement dates and times from I/B/E/S on WRDS, matched to OptionMetrics names by 8-digit CUSIP while the name
held it: 61,650 announcements of 969 names, 1995 to 2025-04. `scripts/earnings_v8.py` (exploratory,
`runs/v8/earnings.json`) gives each straddle three features: a reaction day inside its life, days to the next one,
and a reaction in the last 30 days. The model sees projected dates (each announcement moved 364 days later), which
are known in advance. A second model sees the actual dates, an upper bound, since actual dates are not known that
early. Features stay missing until I/B/E/S covers the name on the signal day, so coverage that starts later cannot
leak in.

- I/B/E/S covers 83.2% of the monthly straddles. The projected date lands
  within 3 trading days 72.2% of the time and within 7 days 92.3%, and its
  inside-the-life flag agrees with the actual one 91.4% of the time.
- Straddles whose life spans an announcement earn +3.9% of premium before costs and +1.0% after medium costs, against −0.0% and −3.3%
  for the rest (by actual date, so descriptive).

| Model | Rank IC | Top fifth, medium costs | Top fifth, tight half |
|---|---|---|---|
| Without earnings dates | 0.087 | +0.7% (t 0.5) | +1.6% (t 1.2) |
| With projected dates (known in advance) | 0.086 | +1.7% (t 1.3) | +2.4% (t 1.7) |
| With actual dates (look-ahead upper bound) | 0.092 | +2.3% (t 1.8) | +2.1% (t 1.6) |

- **The ranking does not improve.** With projected dates the rank IC is unchanged (t −0.5), and
  even the actual dates only reach 0.092 (t 1.7). The existing features (the term structure of implied vol among
  them) already carry most of what the calendar says.
- **The top fifth does earn about a point a month more,** but none of the 16 books comes near t 3.

## 7. What this means, and its limits

- The forecast finding is solid: implied vol carries what price history knows about the next month's vol,
  on new years and new names.
- The trading finding is narrower. A model can rank straddles well enough to beat the average straddle by
  about 4% of premium a month, out of sample in two periods, but buying straddles starts from the variance
  premium and pays the spread, and the book does not clear zero at the costs assumed here.
- Selling straddles does not change that. The model picks which straddles to sell about as well as which
  to buy, but with a weekly hedge the short side starts without the variance premium, pays the same costs,
  and carries the crash months.
- Noise limits the trade as much as cost. A monthly sd of about 20% of premium means an edge of 1 to 2% a
  month needs decades of months to separate from zero; long-short books halve the sd but also the edge.
- The SPY-hedged book is the lead worth testing on new data: years after 2025-04 were not used. Its loss of the
  edge after 2018 may be chance or a change in the market for selling volatility; these years cannot tell which.
- Execution near half the quoted spread (timed trading) would move the book close to the low cost level
  (+1.3% and +2.7%), which this study did not test.
- Not covered: stock bid/ask spreads (not on disk); surfaces for the non-project names
  (only near-the-money rows were pulled); margin; trades held across delistings (survivors only).

## 8. Reproducing

```bash
OM=<main checkout>/data/optionmetrics
python scripts/fetch_optionmetrics.py ...           # WRDS environment; see the script's usage
python scripts/bridge_optionmetrics.py --om-dir $OM
python scripts/presample_run.py rehearse --om-dir $OM   # the blind run itself is spent
python scripts/breadth_trade.py breadth --om-dir $OM
python scripts/breadth_trade.py trade --om-dir $OM
python scripts/longvol.py develop --om-dir $OM          # register, test and confirm are spent
python scripts/longvol_walkforward.py --om-dir $OM
python scripts/cost_study.py register                  # its single run is spent
python scripts/explore_v8.py --om-dir $OM
python scripts/dispersion.py --om-dir $OM
python scripts/fetch_earnings.py fetch --data-dir $OM     # WRDS environment, like fetch_optionmetrics.py
python scripts/earnings_v8.py --om-dir $OM
python scripts/check_v8_report.py
```
