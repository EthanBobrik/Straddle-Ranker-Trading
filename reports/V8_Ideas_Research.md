# What could make this project better after V7: a research review

**December 2026 · Literature, open-source repositories and data sources, judged against what V6 and V7 found**

---

## 1. Answer

The forecast itself is close to saturated. V6 and V7 found that once implied vol of the matching maturity is in the model, nothing tried adds to it. The literature agrees: the ideas that beat HAR in published work (realized quarticity, semivariances, jumps, machine learning, model-free implied variance) were mostly tested without implied vol in the model, or with intraday data this project does not have. A new predictor is the least promising place to spend V8.

The useful levers are elsewhere, in this order:

1. **Measure better, not model better.** About half the 5-day forecast error is noise in the close-to-close target, about a fifth at 21 days. A range-based proxy built from the open, high, low and close already on disk, or free intraday bars, makes tests sharper at 5 days. It is not a new predictor.
2. **Get data no forecast has seen.** V7's one positive result (a 7-day implied vol at 5 days) has never been tested out of sample. Free sources now exist to do that: Cboe volatility indices, ThetaData's free end-of-day tier, Alpaca's free historical bars, and a forward-collected chain archive.
3. **Fix the trade's cost model before asking for more skill.** About 70% of the primary-level cost is the 7 bp hedge charge, not the option spread. Netting hedges across overlapping straddles cuts it by about 40%. That still does not make the trade pay: the break-even rank IC falls from 0.22 to about 0.15, while the forecasts have 0.053.
4. **Widen the universe.** The second option source carries far more than 14 symbols. Breadth raises test power and is where the literature finds option mispricing. It is the biggest untested lever, and the riskiest.
5. **Report inference the way current practice recommends.** The level constant's 21-day result turns on one fold (early 2020) and on the choice of test. It should be labeled fragile, not settled with more 3-fold holdouts.

Sections 2 to 6 give the evidence, Section 7 says what is solid and what is not, Section 8 lists what was not covered, and Section 9 is a proposed V8 plan (my synthesis, not a finding).

### How this review was done

Five research agents each took one area: measurement, models, the trade, evaluation, and repositories/data. Each read primary sources in full: papers (journal versions, or working papers where paywalled), package source code, and data-vendor documentation, 80 sources in all. A critic then looked for contradictions and gaps, and five verifiers rechecked the claims the recommendations rest on against the primary source. I closed the remaining contradictions myself (Alpaca's free tier, DoltHub's breadth, how development DM tests are computed).

**One caution about this review.** Several agents checked ideas with exploratory numbers computed on the development folds: the range proxy, top/bottom-2 trading, the level constant's robustness, and Cboe index correlations. Those comparisons are therefore no longer blind on 2018-04 to 2025-04. Under the project's own rules, any of them taken into V8 must be pre-registered and tested on data dated after the development window, or reported as post-hoc.

**A correction to the project's own description.** Development DM tests use Newey-West with h−1 lags and normal p-values (`stat_tests.diebold_mariano`). Fixed-b critical values are used only in the power study and the holdout verdict. The agents' brief said otherwise, and Section 4.1 accounts for this.

---

## 2. Measuring volatility better

### 2.1 The target is a noisy proxy, and it is noisiest at 5 days

The target is the sum of 5 or 21 squared close-to-close returns. Patton (2011, *J. Econometrics* 160) shows that QLIKE and MSE still rank forecasts correctly when the proxy is noisy, provided it is conditionally unbiased. Noise costs power, though. In his IBM example, the same QLIKE comparison is significant at 5% with 5- to 65-minute realized variance, but only at 10% with daily squared returns. Andersen and Bollerslev (1998, *Int. Econ. Rev.*) make the same point: daily GARCH forecasts look poor against squared returns (R² about 0.05) and good against 5-minute RV (about 0.48).

Measured on this project's predictions (exploratory, development data, rechecked by a verifier):

| Horizon | Anchor log-MSE vs close-to-close | vs range proxy (overnight² + Garman-Klass, rescaled) | Share of error that is target noise |
|---|---|---|---|
| 5 days | 0.210 | 0.098 | about half |
| 21 days | 0.104 | 0.083 | about a fifth |

The effect on test power is uneven. At 5 days, one comparison (earnings flags) sharpens: its t rises from 3.35 to 3.96, and the folds it wins go from 24 to 27 of 29. The others barely move, and one falls slightly. At 21 days t-stats change by 0.1 or less, though fold win counts shift. The verifier found three caveats. These t-stats are simple Newey-West ones, not the project's panel test. The figure depends on which copy of the price data is used (4.54 on another copy). And the script's rebuilt close-to-close target differs from `target_rv` on 4.5% of 5-day rows.

**What this means here:** a range proxy is worth pre-registering as a *secondary* target at 5 days only. The close-to-close target stays primary, because delta-hedged straddle P&L is earned on close-to-close moves.

### 2.2 Range estimators as predictors: skip

Parkinson, Garman-Klass, Rogers-Satchell and Yang-Zhang are 5 to 8 times more efficient than squared returns for one day's variance. But V6 already tried range-based HAR terms, and they tied the anchor. Clements and Preve (2021, *JBF*) find range-based HAR roughly matches RV-based HAR at 5 to 22 days, so there is no reason to expect a gain once implied vol is in the model. `src/volregime/data/range_vol.py` already exists for the proxy use.

### 2.3 Intraday data is now free, and it helps evaluation more than forecasting

Alpaca's free Basic plan can download historical bars from the full-market SIP feed back to 2016, provided each request ends at least 15 minutes in the past. The researchers disagreed on this. I resolved it from Alpaca's FAQ and its plan page (both updated autumn 2026): the "IEX only" limit applies to live streaming, not to history. That gives 5-minute realized variance for all 14 names from 2016. Liu, Patton and Sheppard (2015, *J. Econometrics*) compared over 400 realized measures and found 5-minute RV hard to beat.

The limits are real, though. About 40% of these names' close-to-close variance happens overnight (0.36 to 0.53 by name), and that part stays one noisy squared return under any intraday measure. The data also starts in 2016, so it cannot cover the earlier training years. HARQ (Bollerslev, Patton and Quaedvlieg 2016) needs this kind of intraday quarticity, but its gains were shown without implied vol in the model. So the main use is a cleaner evaluation proxy, not a new input.

---

## 3. Forecast models

| Idea | Evidence | Why it is or is not worth trying here | Verdict |
|---|---|---|---|
| Per-name level on top of pooled slopes (shrunk intercepts, or a per-name trailing IV²/RV² ratio) | Bollerslev, Hood, Huss and Pedersen (2018, *RFS*): pooled slopes with per-asset levels beat per-asset fits. Prokopczuk and Wese Simen (2014, *JBF*): a trailing VRP correction cut MAPE by 3 to 7 points, on commodity futures. Audrino and Chassot (2024 preprint, 1,445 stocks): per-stock HAR beat pooled HAR at 1 day. | V6's pooled online level correction tied, and the level dimension is exactly where G2 is fragile (Section 4). One pre-registered test at most. | worth testing |
| Refit the anchor more often within a fold | Audrino and Chassot (2024): refitting every 2 to 5 days instead of daily "substantially" worsened 1-day forecasts. | With an expanding window of years, 63 more days barely moves OLS, so expect little. | weak; cheap |
| HARQ-h with a daily quarticity | Bollerslev, Patton and Quaedvlieg (2016): QLIKE about 0.88 of HAR at monthly horizons, with 5-minute RV. | No version with implied vol was found, and a sum of 5 or 21 r⁴ values is far noisier than intraday quarticity. | weak |
| Semivariance or leverage HAR, a market-vol factor, estimating by QLIKE directly | Patton and Sheppard (2015) and others, all without implied vol. | Price-derived; same class as everything that tied in V6 and V7. | weak |
| Model-free implied variance instead of ATM IV | Taylor, Yadav and Zhang (2010): ATM IV beats model-free for most individual stocks. | Contradicts the switch, except as a source-stable stand-in (Section 5). | skip |
| Machine learning, deep HAR | Christensen, Siggaard and Veliyev (2023, *J. Fin. Econometrics*) report ML gains over HAR, but without implied vol. Audrino and Chassot find a well-refitted HAR in the 90% model confidence set for 85% of stocks. | V6's network already added nothing over the anchor. | skip |
| HAR-J/CJ jumps, Heston/Bates spot vol, SVI/SSVI surfaces | Need intraday data or a full chain. | No gain mechanism once implied vol is in the model. | skip |

Code worth reading: [JLDC/HARd-to-Beat](https://github.com/JLDC/HARd-to-Beat), the replication code for Audrino and Chassot, shows clean pooled-versus-individual HAR and refit-frequency experiments. [bashtage/arch](https://github.com/bashtage/arch) already ships HAR-type mean models and is a declared dependency.

---

## 4. Evaluation and inference

### 4.1 The level constant is fragile, and the cause is one fold

The verifier reran the development predictions (G2 at 21 days, gain 0.053, 1,764 days) under the settings Lazarus, Lewis, Stock and Watson (2018, *JBES*) recommend:

| Test | t | p or critical value |
|---|---|---|
| Newey-West, 20 lags, normal p (the project's development test) | 1.97 | p 0.049 |
| Newey-West, 55 lags, fixed-b | 1.74 | critical value 2.05 |
| Equal-weighted cosine, ν = 58 | 1.71 | p 0.093 |
| Ibragimov-Mueller t-test over the 28 folds | 1.63 | p 0.115 |
| Sign-flip randomization (Canay-Romano-Shaikh) | | p 0.037 |

One fold decides it. The fold starting 2020-01-15 gains 0.869, about 59% of the total, while the other 27 average 0.023. Without that fold the cosine test turns significant (p 0.042) and the sign-flip test does not (p 0.075). At 5 days the constant is clearly significant (cosine t 4.63, 25 of 28 folds). Every implied-vol claim survives every test (G1 cosine t 4.09).

**Reading:** "the level constant at 21 days is fragile and rests on one fold" is the honest statement. That also explains why it flipped sign between the two holdouts.

### 4.2 Size holdouts for what they can detect

Fold-level arithmetic, rough and inflated by the COVID fold:

| Claim | Fold SD of gain | Folds needed for 80% power |
|---|---|---|
| G2, level constant at 21 days (gain 0.053) | 0.172 | about 83 (about 64 without the COVID fold) |
| G1, IV over HAR (gain 0.092) | 0.136 | about 17 on a fold test; 3 already sufficed on the day-level test |
| A nested input at the 5% floor | n/a | about 3 to 4 |

So a holdout of about one year can test large replications, and NO-GAIN checks on nested inputs. It cannot test the level constant. Qu, Timmermann and Zhu (2024, *IJF*) give panel forecast-comparison tests that stay valid with few clusters, and they back the fold-level tests above.

### 4.3 Summarize the ledger with one statement

The `arch` package (already a dependency) has `MCS`, `SPA` and `StepM` in `arch/bootstrap/multiple_comparison.py`. A verifier ran the Model Confidence Set (Hansen, Lunde and Nason 2011, *Econometrica*) on the four V7 development forecasts. The 90% set is the anchor alone for block sizes 21, 42 and 63. At 95% it also holds HAR+IV without the constant (eliminated at p 0.046 to 0.062). That restates "constant unresolved" in one line.

An SPA test of "does anything in the ledger beat the anchor" would turn the project's headline into a formal statement adjusted for data snooping. Both are descriptive on the development folds, because the variants were built there. The bootstrap and HAC answers also disagree on marginal effects (SPA p 0.01 for the constant, against 0.09 to 0.12 for the cosine and fold tests), so neither settles G2.

---

## 5. Data that fills the gaps

| Source | What it gives | Checked | Limits |
|---|---|---|---|
| Cboe volatility indices (VIX, VXN, RVX, VXAPL, VXAZN, VXGOG, VXGS; VIX9D for SPY) | A 30-day implied vol from one source in every period for 7 names, including QQQ and IWM, which DoltHub lacks. Free daily CSVs, current to 2026-12-07. | Log-level correlation with the project's `log_iv21` 0.975 to 0.991 from 2018; daily changes 0.86 to 0.96 | A variance-swap measure from out-of-the-money options, not ATM IV, about 6 to 17% higher. For the ETFs it comes from index options. Cboe's terms bar storing the values in a database or redistributing them without permission. |
| ThetaData free tier | End-of-day NBBO for every listed expiry, weeklies included, so a 7-day and 30-day IV for all 14 names | Docs read | The docs contradict themselves on history depth ("from 2023-06-01" vs "1 year") and on the rate limit. No open interest or vendor IV on the free tier. Personal use only. Needs a free account and a local Java terminal. |
| Alpaca Basic (free) | Historical SIP minute bars back to 2016 | FAQ and plan page read | Requests must end at least 15 minutes in the past. Bars need cleaning (half days, auction prints, split adjustment). Needs a free account. |
| yfinance `option_chain()`, collected forward | Bid, ask, volume and open interest for every expiry, from today on | Code read | No history, so it starts a clean archive only from the day it starts. Timing of snapshots is uncontrolled. Personal use. |
| DoltHub `post-no-preference/options` | Already used. More than 596 symbols on 2026-12-04 (my query timed out after the letter G), and a `volatility_history` table with daily vendor IV and HV per symbol (AAPL from 2019-02, 1,334 days) | Queried | About 4 expiries a day, 14 to 66 days out, no volume or open interest. Vendor IV method unknown. CC BY-SA. |
| WRDS OptionMetrics | The standard academic source | Not checked | Only through a university subscription. |

Dead or unusable: the original option source, Cboe's delayed-quote JSON, the Oxford-Man realized library, and Databento without a price estimate.

---

## 6. The trade

### 6.1 Costs: the hedge is the problem, not the options

From the saved trades (rechecked two independent ways): at the primary level, the option spread costs 1.37% of premium (half of the 2.74% quoted half-spread). The hedge costs 3.14% (0.45% per bp × 7 bp). The hedge is 70% of the cost, and for SPY it costs more per bp than the option spread does.

The literature supports a lower hedge charge. Bali, Beckmeyer, Mörke and Weigert (2023, *RFS*) find hedge costs second-order: their high-minus-low falls from 1.27% to 1.24% a month when hedging is charged. Frazzini, Israel and Moskowitz find about 11 bp of impact for institutional parent orders about 1.2% of daily volume. A small hedge in SPY or AAPL is a tiny fraction of volume.

On the option side, Muravyev and Pearson (2020, *RFS*) find effective spreads average 53% of quoted, and 16% for execution timed off the stock price. That is intraday, timed execution, which a book trading at the close cannot claim. So 0.5 of the quoted half-spread is a defensible primary level. Goyenko and Zhang (2020 working paper) add a warning: returns measured from 4pm mids are 70 to 100 bp higher than from morning mids. That flatters any "sell all" result.

### 6.2 What would lower costs

| Change | Local estimate | Verdict |
|---|---|---|
| Hedge the net delta per name across the ~21 overlapping straddles | Net/gross hedge turnover 0.60, so about 40% less hedging | strong, cheap |
| Hedge weekly or within a band instead of every close | Turnover roughly ∝ 1/√interval (a standard approximation, not from a cited paper). Raises P&L variance. | worth testing |
| Trade only the extremes after subtracting each name's cost (Bali et al. sort on cost-adjusted predictions) | Top/bottom-2 earns 2.45% gross vs 1.34% for the median split (exploratory, development data) | worth testing; only 14 names |
| Trade toward a target book (Gârleanu and Pedersen 2013, *JF*) | 21% of option quantity offsets within name and expiry | worth testing; needs a book simulator |

**What it adds up to:** taking the 40% netting at face value moves the medium-level break-even from a rank IC of 0.22 to about 0.15 to 0.16. The anchor's rank IC is 0.053 and its P&L stays negative (about −1.9% of premium). None of these makes the trade pay. They make the cost model honest, which a future, better signal would need.

Other cross-sectional predictors of straddle returns (Goyal and Saretto 2009; Cao and Han 2013; Vasquez 2017; Zhan, Han, Cao and Tong 2022) were found mostly in broad, less liquid samples. The researchers rated them "skip" for 14 mega-caps, which leads to Section 8.

---

## 7. Confidence and contention

| Claim | Confidence |
|---|---|
| New predictors are unlikely to beat implied vol of the matching maturity | High: the project's own V6/V7 evidence plus a literature that rarely includes implied vol |
| Target noise is about half the 5-day error | Medium: one proxy construction, one price copy, development data |
| A range proxy raises test power at 5 days | Low to medium: one comparison sharpened, the others did not |
| The hedge is about 70% of primary-level cost | High: reproduced two ways |
| Netting cuts hedging by about 40% | Medium: a proxy, not a path re-simulation |
| The 21-day level constant rests on one fold | High: reproduced, per-fold numbers shown |
| Alpaca free historical SIP back to 2016 | High: vendor docs, read twice |
| ThetaData free history from 2023-06 | Low: the vendor's own pages contradict each other; needs a test account |
| Cboe indices as a stand-in IV | Medium: high level correlation, but a different measure, with storage restrictions |

Contradictions resolved: Alpaca (free SIP history, yes); proxy power at 21 days (the measurement, which showed little change, overrides one agent's guess); model-free IV (skip as a better predictor, usable only as a source-stable stand-in).

---

## 8. Gaps: what this review did not cover

These came up in the critique and were deliberately not researched in this pass:

- **Training on what is traded.** Every forecast idea optimizes QLIKE on volatility, but the trade ranks the forecast-minus-IV gap across names. HAR-RV already ranks slightly better than the anchor (0.055 vs 0.053), so QLIKE gains don't become ranking skill. A rank or pairwise loss on the gap, or on straddle returns, is untested. *Deferred: it is a new modeling question and needs its own review.*
- **Breadth and universe choice.** The fundamental law (IR ≈ IC × √breadth) and the option-return literature both point to a wider universe. DoltHub has more than 596 symbols. The 14 names were also chosen with hindsight as today's mega-caps, a survivorship risk nobody has checked. *Deferred: needs a coverage scan and per-name cost data. This is the largest open lever.*
- **Dispersion (index vs constituent) trades.** SPY plus 11 single names, all in DoltHub. A different trade that forecasts correlation. *Deferred: a new trade class.*
- **Sequential, or "anytime-valid", holdout designs** (alpha spending, e-values) for a holdout that grows month by month. These attack the 15 to 23% false-CONSISTENT rate directly. *Deferred: methodology lead only.*
- **Matching the trade's tenor to where the forecast is good.** V7 found its gain at 5 days with a 7-day IV, while the trade uses 30-day straddles. *Deferred: needs short-dated chains, which ThetaData's free tier may supply.*

---

## 9. Proposed V8 (my synthesis, not a finding)

Built from Sections 2 to 6, cheapest and safest first. Every step keeps the project's rules: pre-register before looking, use one ledger, put fresh data last.

1. **Report what V7 already has, more carefully (no new data).** Add a sensitivity table to the V7 report: cosine, fold and sign-flip tests next to the pre-registered DM, plus an MCS and SPA over the ledger, all labeled post-hoc. State that the 21-day level constant rests on one fold.
2. **Make the cost model honest (no new data).** Split each trade's cost into option and hedge parts. Pre-register hedge netting and a lower hedge charge as sensitivities, and report the new break-even band. Say plainly that the trade stays shut at today's ranking skill.
3. **Start fresh-data collection now.** Calendar time is the bottleneck, so this has to begin first. Collect daily forward chains (yfinance, with volume and open interest), the Cboe indices for 7 names, and, if the user opens free accounts, ThetaData end-of-day and Alpaca bars. Nothing collected from now on has been seen.
4. **Pre-register V8 on that data.** Take V7's 7-day IV result out of sample at 5 days, with the range proxy as the secondary target. Use a holdout of at least a year, sized by Section 4.2. Do not spend it on the level constant.
5. **Scope the breadth question separately.** Scan DoltHub's coverage and data quality for a few hundred liquid names before deciding whether V8 widens the universe. It may be where any trade edge lives, and it is also where costs are highest.

What I would not do: add another predictor at the same maturity, retrain the network, or spend another 3-fold holdout on the level constant.

---

## Sources read

**Papers.** Patton (2011) *J. Econometrics* 160:246–256 · Hansen and Lunde (2006) *J. Econometrics* 131:97–121 · Andersen and Bollerslev (1998) *Int. Econ. Rev.* 39(4) · Liu, Patton and Sheppard (2015) *J. Econometrics* 187:293–311 · Patton and Sheppard (2009), *Handbook of Financial Time Series* · Clements and Preve (2021) *JBF* 133 · Bollerslev, Patton and Quaedvlieg (2016) *J. Econometrics* 192:1–18 · Bollerslev, Hood, Huss and Pedersen (2018) *RFS* 31(7) · Audrino and Chassot (2024) arXiv:2406.08041 · Prokopczuk and Wese Simen (2014) *JBF* 40:303–320 · Christensen, Siggaard and Veliyev (2023) *J. Fin. Econometrics* · Taylor, Yadav and Zhang (2010) *JBF* · Lazarus, Lewis, Stock and Watson (2018) *JBES* 36(4) · Coroneo and Iacone (2020) *JAE* · Qu, Timmermann and Zhu (2024) *IJF* 40(3) · Hansen, Lunde and Nason (2011) *Econometrica* 79(2) · Bali, Beckmeyer, Mörke and Weigert (2023) *RFS* · Muravyev and Pearson (2020) *RFS* · Zhan, Han, Cao and Tong (2022) *RFS* · Gârleanu and Pedersen (2013) *JF* · Frazzini, Israel and Moskowitz (2012 draft) · Goyenko and Zhang (2020 WP) · Fu, Li, Musto and Pearson (2025, SEC DERA WP).

Where a journal version was paywalled, the agents read the working-paper version, and the full per-idea source list is kept in the research output. Patton (2011) and Muravyev and Pearson (2020) were read as working papers, and some numbers may differ slightly from the published versions.

**Code.** bashtage/arch (`arch/bootstrap/multiple_comparison.py`) · JLDC/HARd-to-Beat · ranaroussi/yfinance · marcdemers/py_vollib_vectorized · optopsy (rated skip).

**Data documentation.** Cboe index history CSVs and the Volatility Index Mathematics Methodology · ThetaData v3 subscriptions and option EOD endpoint docs · Alpaca market-data FAQ and plan page (both read 2026-12-07) · DoltHub `post-no-preference/options` (queried 2026-12-07).
