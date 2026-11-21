# Methodology

This document explains how the pipeline turns the raw ERP extract into a 19-month forecast. Every number here
comes from the pipeline outputs. Re-running `python run_pipeline.py` regenerates them.

## 1. Cleaning: errors are fixed, never guessed

The raw `train.csv` has 248,248 rows. After cleaning there is one row per Date x SKU x Region over each
series' active span: 245,548 rows, 3,083 series. Every fix is logged row by row in `outputs/dq/dq_issues.parquet`.

How the less obvious errors were found:

- **Missing regions.** Record_IDs are issued in order of SKU, then region, then month. A blank region is
  therefore the region of its neighbouring Record_IDs. This recovered all 737 blank regions without guessing.
- **Missing rows.** The same ordering shows 982 gaps in the Record_ID sequence. Each gap is a month that the
  extract lost. These months stay missing, never zero (rule 3). 27 of them are filled from the stockout file,
  which records what was shipped.
- **Prices.** Each SKU has one list price per year, the same in every region. Deviations fall into exact
  groups: x100 (cents), x0.89 (Europe Jan-Mar 2022 invoiced in EUR), x10 (India Jul-Dec 2021, units recorded in
  packs of 10), and zero prices on shipped rows. The Jul-Dec 2022 price is exactly 1.06 x list in every row.
  That is the raw-material surcharge from the events calendar, so it is real and kept.
- **Units vs revenue.** When units and revenue disagree by a power of ten, the side closer to the series'
  local level wins. Units are recovered from revenue / price where units are blank.
- **Zero orders.** Every one of the 35,805 zero-unit rows has price 0. Blank or '-' units with price 0 and
  revenue 0 carry the same signature, so they are zero orders.
- **Year typo.** 30 rows are dated 2062. Their Year column and load timestamp both say 2026.

Before vs after: revenue reconciles on 97.9% of raw rows and on 100% after cleaning. Label variants shrink
from 31 regions to 6, 17 channels to 4, 220 customer spellings to 12, and 667 date strings to 94 months.

## 2. Errors vs real events

The anomaly register (`outputs/anomalies/anomaly_register.csv`) has about 20,000 entries. `Is_Error` separates
data errors (fixed in cleaning) from real events (kept and modelled, or excluded from the training target).

| Real event | Evidence | Treatment |
|---|---|---|
| Recorded stockouts (5,830 months) | inventory_stockouts.csv | Demand = Requested_Units |
| Backorder catch-up (1,048 months) | next month after a listed backorder ships about +1.0 x the backorder | Demand = shipped - backorder |
| Unrecorded chip-shortage stockouts (1,067 months) | ELA months missing from the file are as depressed as listed ones | Demand = shipped / measured fill rate of that month |
| Pre-buy before the +9% rise (EV-030) | Dec 2022 at 1.20x seasonal normal, Jan 2023 at 0.89x | Kept in history; removed from the training target |
| One-off bulk orders (342) | more than 4x the local level, revenue reconciles | Kept in history; capped in the training target |
| COVID-19 lockdowns | demand halves Apr-May 2020 | Kept; down-weighted in training |
| Nexon Europe strike (EV-038) | Oct-Nov 2023 at 25% of normal | Kept; replaced by the normal level in the target |
| Helios India second line (EV-052) | +21% permanent step from Sep 2025 | Level shift; earlier history down-weighted |
| Customer switches (23 series) | one customer replaces another on a SKU-region | Level after the switch drives the forecast |
| Lost accounts (16 series) | 10-19 months without orders up to Oct 2026 | Forecast 0, listed for planners |
| Ordering-cycle changes (63 series) | zero share moves between monthly, every 2nd and every 3rd month | Order pattern of the last 24 months drives the phase |
| Holidays | the same series ship 0 in Europe in August and North America in July every year | Learned from each series' own calendar-month zero rate |

## 3. Drivers

See `docs/DRIVERS.md`, produced by the drivers stage, for the macro lead/lag analysis, lag stability, EV shift
and event effects. In short, family demand follows the industrial cycle with a 1-4 month lead. Hydraulic
Systems tracks ISM PMI most closely (lag 3-4, partial R2 about 0.9). Electrical Assemblies tracks new vehicle
orders (lag 1-2). Brake, Chassis and Powertrain track auto production (lag 2-4).

## 4. Forecasting

### Evaluation

Rolling-origin backtest with 5 origins (2023-03, 2023-09, 2024-03, 2024-09, 2025-03). Each is scored on the full
19-month horizon against unconstrained demand, at SKU x region x month. WAPE = sum |actual - forecast| / sum
actual. Bias = sum (forecast - actual) / sum actual.

### Models compared

| Model | Idea | 5-fold WAPE |
|---|---|---|
| Seasonal naive (baseline 1) | same month last year | 36.7% |
| 12-month moving average (baseline 2) | flat mean of the last 12 months | 49.9% |
| Seasonal moving average | 12-month mean x region-family seasonal index | 49.4% |
| Croston SBA, TSB | intermittent-demand methods | 50.2%, 50.0% |
| Damped ETS | damped-trend smoothing on deseasonalised demand | 49.9% |
| Structural model | level x seasonality x order pattern, hand-built from the data structure | 33.2% |
| Global LightGBM, one learner | one direct multi-horizon model across all series | 27.3-27.4% |
| Global LightGBM, one learner + level features | the same with long-window levels and macro / EV paths | 26.8-26.9% |
| Recipe v2 | 3-learner ensemble x fixed-strength macro, EV and level corrections | 26.8% |
| LightGBM ensemble + nested correction (v3) | 6-learner ensemble x nested macro, EV/ICE and level correction | 26.3% |
| **Final (recipe v4)** | equal-weight stack of the v3 forecast, Fable structural, Astra dynamic factors and Astra cadence models | **25.3%** |

### The global model

Each learner is trained on (series, origin, horizon 1-19) examples. Training origins are spaced every 2 months
and every training target is at or before the forecast origin. The target is demand at origin + h divided by
the series' 12-month mean. Features use data up to the origin only:

- lags, rolling means, zero shares, trend and year-on-year growth;
- same-month values of the last three years;
- the series' order pattern by calendar month (which months carry an order) and holiday zero rates. These are
  the most important features: the order pattern alone carries about half of the split gain;
- region x family seasonality, calendar events in the target month, the January price increase (pre-buy);
- lifecycle age and months to EOL, customer-switch recency, the Helios capacity step, region age for MEA;
- pooled growth of related series: the same SKU in other regions, family x region, powertrain x region and
  customer x region (two of the three learners);
- changes in the macro indicators between the origin and the target month at leads of 1-3 months (the macro
  file includes the forecast window).

The ensemble has six learners in two sets of three (`celeris/models/ensemble.py`, `ensemble_level.py`). Within
a set the learners differ in features (with or without pooled growth), Tweedie power (1.2 or 1.3), tree size
(63 or 127 leaves) and sampling; a leave-one-fold-out search over eight candidate learners chose this mix.

The second set adds 41 level and macro-path features (`celeris/models/features_level.py`). An oracle that only
fixes each series' 19-month level would lower WAPE from 26.8% to 24.2%, so the level is where most of the
reducible error sits. The new features are:

- long-window levels: 36-month level with the older years deflated by family x powertrain growth, the median of
  6-month windows, a trimmed 12-month mean, seasonally adjusted 12/24/36-month levels after the latest known
  customer switch, exponentially weighted levels, and de-seasonalised 3- and 6-month means;
- levels relative to related series: the 36-month level re-scaled by the region x family or same-SKU growth,
  and the group 36-month / 12-month ratios;
- the region x family aggregate's same-month history;
- the macro and EV paths over the horizon: the family's leading-indicator multiplier path, EV / ICE adoption
  paths with elasticities fitted on data up to the origin, and each indicator's deviation from its 12-month mean.

The second set trains on origins T-2, T-4, ... instead of T-1, T-3, ..., so it includes origins in the forecast
origin's calendar month, and the two sets together use every past month. On their own the new learners score
26.8-26.9% against 27.3-27.4%. The six-learner mean scores 26.8%, against 27.2% for the first three.

**No look-ahead.** Customer switches are only known from the month they happen. At each origin the model uses
only switches known by then, both for its features and for down-weighting pre-switch history. A test keeps
the backtest honest: no feature at origin T reads an actual after T.

### Nested correction after the model

The ensemble mean F is corrected with six signals known at the origin (`celeris/models/correction.py`):

    F'(s, h) = F(s, h) x clip(exp(b1 lm + b2 evr + b3 icer + b4 anc + b5 l24 + b6 gg), 0.5, 2)

| Signal | Meaning |
|---|---|
| lm | family macro path: log of the family's leading-indicator multiplier (indicator and lead fitted at the origin) |
| evr | EV-only SKUs: EV adoption index at the target month minus its 12-month mean at the origin |
| icer | the same for ICE-only SKUs, which move against EV adoption |
| anc | log of level-implied 19-month total / forecast total; level = exponentially weighted de-seasonalised mean (half-life 18 months, last 60 months, after the latest known customer switch) |
| l24 | the same with a flat 24-month level |
| gg | family x powertrain group: forecast growth vs the group's trailing 12-month level |

The coefficients b are fitted by minimising WAPE (L1), plus 0.25 x family-month WAPE and 0.25 x total-month
WAPE, on the ensemble's own forecasts at twenty calibration origins: 2021-03, then every quarter from 2021-09
to 2026-03. The fifteen that are not backtest origins are fitted once and cached (`outputs/backtest/calib_*.parquet`).
**For origin T the fit uses only calibration origins before T and target months up to T**, so the evaluated fold
never informs its own correction and no actual after T is used (`tests/test_leakage.py` checks both). The
final forecast at 2026-10 uses all twenty origins. Series held by Helios Auto Parts India at the origin, whose
level steps up with the second line (EV-052), get no level anchor.

The fitted coefficients are stable across folds. At 2026-10 the macro path enters at about half strength, EV
adoption at about 0.37 per 10 index points, and the two level anchors with about 0.15 and 0.22. In recipe v3 the
correction lowers WAPE from 26.8% (six-learner mean) to 26.3%, and family-month WAPE from 7.4% to 5.9%.

It replaced the fixed-strength macro (x0.5), EV (x0.25) and 36-month anchor (weight 0.2) of recipe v2
(`celeris/models/postprocess.py`, kept for reference). Fitting the strengths on past errors, and separating
EV-only from ICE-only SKUs, is what helped: EV-only WAPE fell from 30.1% to 27.4%.

### The stacked forecast

The final forecast (recipe v4, `celeris/models/stack.py`) is the equal-weight average of four forecasts. The first
is the corrected ensemble above, called `ours`:

    final = 0.25 x ours + 0.25 x fable_structural + 0.25 x astra_dynamic_factors + 0.25 x astra_cadence

| Member | Source | Idea |
|---|---|---|
| ours | this project, recipe v3 | six global LightGBM learners x the nested correction above |
| fable_structural | Fable | structural order-cycle model: level x regional and family seasonality x moving holidays x macro family index x EV effect x launch ramp x phase-out; orders accumulate the latent demand of the months since the previous order |
| astra_dynamic_factors | Astra | up to seven latent SKU-month factors across regions on top of macro, season, event and lifecycle effects |
| astra_cadence | Astra (`Lab_Mixed`) | cadence model: probability of an order each month times a median order size |

Fable and Astra are independent solutions to the same problem that were supplied to the team. Their model code is
vendored unchanged in `external/` (see `external/README.md`). Fable's structural model is not the hand-built
structural model in "Models compared".

| Forecast | Row WAPE | Bias | Family-month | Region-month | Total-month |
|---|---|---|---|---|---|
| **Stack (recipe v4, equal weights, final)** | **25.29%** | **-4.5%** | **5.40%** | **5.02%** | **4.71%** |
| ours (recipe v3) | 26.32% | -4.1% | 5.86% | 5.20% | 4.41% |
| Fable structural | 26.81% | +0.1% | 5.48% | 4.52% | 3.87% |
| Astra dynamic factors | 26.20% | -10.0% | 10.19% | 10.10% | 10.04% |
| Astra cadence | 25.81% | -3.8% | 5.85% | 5.52% | 4.99% |
| Seasonal naive (best baseline) | 36.73% | -5.2% | 10.13% | 8.83% | 8.23% |

The stack is 1.03 points of row WAPE better than v3, and better in every fold, family, region, channel,
intermittency class and powertrain group. By fold, stack against v3: 26.03% / 27.33% (2023-03), 25.61% / 26.86%
(2023-09), 25.08% / 25.91% (2024-03), 24.78% / 25.79% (2024-09) and 25.02% / 25.75% (2025-03). It is 11.4 points
(31.1%) better than seasonal naive. Family-month and region-month WAPE are better than v3 as well. Total-month WAPE
is 0.3 points worse (4.71% against 4.41%), because the members under-forecast, the dynamic-factor model by 10%.

**How the external code is run.** `celeris/models/external.py` runs each solution in its own subprocess, because
their module names (such as `model`, `panel` and `clean`) would clash with this package. It runs at the twenty
calibration origins of the correction and at the final origin 2026-10. The continuous forecasts are cached in
`outputs/backtest/ext_fable.parquet` and `ext_astra.parquet`, next to a fingerprint of the raw files, the vendored
code, the columns and the origins. A cache is reused only while the fingerprint is unchanged, and recomputing the
external forecasts takes about 4 minutes. A member that has no forecast for a row (a series the external solution
does not model) falls back to our forecast.

**No look-ahead.** A forecast at origin o uses demand up to o only. Fable fits its structure on the demand up to o.
Astra rebuilds the data warehouse as known at o, so later ERP revisions never reach the fit. Macro paths, the events
calendar, lifecycle dates and the customer and channel of the forecast months are inputs, as in the real forecast;
`test.csv` has no customer change inside the window. `tests/test_stack_external.py` perturbs every demand value after
an origin and checks that the external forecasts are bit-identical: for Fable the shipped, demand and stockout
arrays, for Astra the raw `train.csv` rows delivered or loaded after the origin (95,521 rows, 39% of units) and the
later stockout ledger rows. The same file checks that the weights of the fitted alternative come from earlier
origins only (and that they are a convex combination), that a missing member is replaced by our forecast, and that
the external forecasts cover every calibration origin and the test rows. The suite has 100 tests: 92 before the stack
and 8 new.

**Weights.** The four forecasts get equal weights, 0.25 each (`stack.FITTED = False`). No weight is estimated. Out of
sample, equal weights scored a better row WAPE than weights fitted on earlier origins in every fold (see the evidence
table below), so the fitted weights were not adopted. They stay in `celeris/models/stack.py` as a documented
alternative: `fit_weights()` minimises the row WAPE plus 0.25 x the family-month WAPE plus 0.25 x the total-month
WAPE on the calibration rows of earlier origins whose target month is known at the forecast origin (the same rule
and the same penalty strengths as the correction), and `stack.FITTED = True` switches the pipeline to it. The
equal-weight subset without Astra dynamic factors is the alternative if bias and the aggregates matter more than the
row WAPE (see the evidence table below).

**Evidence for the design.** All variants were scored strictly nested on the same five folds in the stacking round
(`research/README.md`, Round 4; `research/round4/r4_stack_variants.py`). The pipeline runs only the adopted one.

| Variant | Result | Verdict |
|---|---|---|
| **Equal weights, 0.25 each, over the four members** | **25.29% row, 5.40% family-month, 5.02% region-month, 4.71% total-month, bias -4.5%** | **adopted**: nothing is estimated, and the row WAPE beats the fitted weights in every fold |
| Weights fitted on row WAPE only | 25.33% row, 6.25% family-month, 5.91% region-month, 5.71% total-month, bias -5.6% | rejected: worse row score than equal weights, and the aggregates are worse than v3 (Astra dynamic factors under-forecasts by 10%) |
| Weights fitted on row WAPE + 0.25 x family-month + 0.25 x total-month (the strengths of the correction) | 25.42% row, 5.24% family-month, 4.70% region-month, 4.29% total-month, bias -3.8% | rejected: better aggregates, but a worse row WAPE than equal weights in every fold |
| Row WAPE by fold, 2023-03 to 2025-03: equal weights against the penalised fitted weights | 26.03%, 25.61%, 25.08%, 24.78%, 25.02% against 26.09%, 25.77%, 25.15%, 24.93%, 25.20% | equal weights better in every fold |
| Stronger penalties, 0.5 and 1.0 | 25.49% and 25.56% row; 5.00% and 4.80% family-month; 4.42% and 4.20% region-month; 3.93% and 3.67% total-month | not adopted: row score worse |
| Penalised fitted weights shrunk halfway toward equal weights | 25.34% row, 5.29% family-month, 4.83% region-month, 4.48% total-month, bias -4.1%; row-only fitted weights shrunk halfway: 25.30% row | not adopted: between the fitted and the equal weights |
| A fitted global scale on top of the fitted weights (penalty 0.25) | 25.50% row, 4.63% family-month, 3.47% total-month | not adopted: row score worse |
| Free non-negative coefficients, no sum-to-one constraint | the same optimum as the sum-to-one weights | the constraint costs nothing |
| Equal-weight subsets of the four members | all four 25.29%; without ours 25.33%; ours + Astra cadence 25.49%; ours + Fable structural 26.00% | not adopted: all four members score best |
| Equal-weight subset without Astra dynamic factors (ours + Fable structural + Astra cadence) | 25.50% row, 4.50% family-month, 3.99% region-month, 3.45% total-month, bias -2.6% | not adopted: worse row score. It is the alternative if bias and the aggregates matter more |
| One more component at a time, in the nested row-WAPE stack of the earlier study: Fable GBM, Astra Lab_DirectHGB, ML (Astra GBM), AdaptiveCalendar, WithinContractTrend, DriverBank, CrossRegionTrend, Prediction, Astra Structural | each adds less than 0.05 points (Fable GBM gets weight 0, ML adds 0.00 points once Lab_Mixed is in) | not adopted; Lab_Mixed added 0.11 points and was kept |
| Our nested correction applied on top of the equal-weight stack | 25.58% row | worse than 25.29%: the external members already carry macro effects |

The windows of the five folds overlap by 13 months, so the folds are not independent evidence.

**Last mile.** The steps after the stack are those of v3. Lifecycle rules (launch analogues, zero after EOL, lost
accounts) are applied to the stack exactly as before. What changes:

- The planned Orion Driveline NA retooling (EV-062, Jul-Aug 2027) is applied to our own forecast only. The 124
  affected rows take our forecast x 0.17 instead of the stack, which removes 4,470 units from our forecast of those
  rows. Fable and Astra carry their own, different shutdown assumptions (0.22 and 0.25).
- The P10 and P90 residual quantiles are fitted on the backtest of the stack, and so is the zero threshold of the
  integer rule (z = 2.5, see below).

### Lifecycle and rules

- **Planned launches with no history** (PTC-029, PMP-020, THM-012). Each takes its predecessor's regional level
  times a launch ramp learned from the six past Replaces_SKU transitions.
- **Predecessors** follow the measured run-down after their successor launches, then 0 after EOL (rule 5).
  test.csv has post-EOL rows for PTC-005, PMP-003 and THM-001. They are forecast as 0.
- **Lost accounts** are forecast as 0.
- **Known future event.** The Orion Driveline North America retooling in Jul-Aug 2027 (EV-062) is scaled by
  the effect of the closest past analogue, the Nexon Europe strike (EV-038), on our own (recipe v3) backtest
  forecasts of the strike months: x0.17, the WAPE-optimal multiplier for those rows. The aggregate demand
  ratio of the strike was 0.25, but per-series ratios are skewed (median 0.16), so the aggregate over-states
  the median month. Leave-one-origin-out, 0.17 lowers the held-out error of the strike rows by about 20% in
  both folds. No catch-up is added afterwards: Nexon's first month back was 0.92x its pre-strike level.

### Integer submission

The submission must be integers. WAPE is minimised by the median, and for a series whose model mean is below
about 2.5 units a month that mean is mostly the probability of a rare order: about 90% of backtest rows forecast
at 0.5-2 units had an actual of 0. Model forecasts below a threshold z therefore become 0 and the rest is
rounded half up (`celeris/models/lastmile.py`). z = 2.5 is fitted on the backtest of the stack; chosen on earlier
folds only it is 4, 4, 2.5 and 2.5 for folds 2 to 5, and the integer backtest WAPE is 25.29%, the same as the
continuous 25.29%. Event, launch and rule rows are rounded without the threshold.

### Ranges and hierarchy

P10 and P90 come from residual quantiles of (actual+1)/(forecast+1) on the backtest of the stack, by intermittency
class, horizon bucket and forecast size. Calibrated on folds 1-4, the P10-P90 band covered 80.7% of fold-5 actuals,
against a target of 80%. Quantiles are also bucketed by forecast size, so coverage is 80.4-81.7% for small and large
series alike. Aggregates use their own, tighter bands calibrated at each hierarchy level. All aggregates are sums of
the integer SKU-region forecasts, so family, region, channel, customer and total add up exactly.

### How close is this to the limit?

Most of the remaining error is noise that a single model family cannot remove. On 1,276 monthly-order Universal
SKU-regions the log deviation of a series from its family x region path has a month-to-month noise sd of about 0.31
and a slower component with sd about 0.14 whose autocorrelation falls from 0.15 at lag 1 to 0.07 at lag 12 and
about 0 by lag 18 (`research/round3/r3_acf2.py`). A simulation of that structure, forecast with a Kalman filter
that knows its parameters (one model family), scores 25.5% WAPE at noise sd 0.30 and 27% at 0.32
(`research/round3/r3_floor_sim.py`). Recipe v3 scored 26.3%, inside that range, and the checks on its cached
backtest agreed that more tuning of that family does not help: adding level anchors of other windows,
series-specific trend extrapolation, horizon- or family-specific correction strengths, recency weighting or other
aggregate penalties moved WAPE by between -0.02 and +0.24 points, all within noise (`research/round3/r3_exp1.py`
to `r3_exp3.py`). For the v3 forecast, phase errors are negligible: only 0.3% of forecast units fall on months with
no order and only 0.1% of actual units on months forecast as zero.

Combining model families did help. The stack scores 25.3%, at the lower edge of the simulated range. The blended
forecasts of the two solutions (Fable: 0.7 structural + 0.3 GBM; Astra: 0.75 dynamic factors + 0.25 GBM) differ from
ours and from each other by 8.8% (ours vs Fable), 11.2% (ours vs Astra) and 12.7% (Fable vs Astra) of units at row
level on the backtest, while their errors share the order noise. Diversity across model families, not more tuning of
one family, is what helped. Further gains are expected to be small: every further component tried added less than
0.05 points (see the evidence table above).

## 5. Limits

- The procurement view values P90 units at selling price, because standard cost is not in the data.
- About 1,100 dips have no event and are not in the stockout file. They may be unrecorded stockouts. They are
  kept as demand and listed for review rather than guessed.
- Interval coverage is calibrated at the row level. Individual series with structural changes can fall
  outside their band more often.
