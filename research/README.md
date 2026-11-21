# Research archive

Model experiments run by the parallel research workflows, kept for reference. The production pipeline does not
import anything from this folder.

- Round 1 (`models/`, prefixes `ei_` ensembles and intermittency, `gt_` LightGBM tuning, `lb_` level and bias
  corrections): 27.3% to 26.8%.
- Round 2 (`round2/`, prefixes `r2f_` level features, `r2s_` stacking and nested post-correction, `r2h_`
  horizon, rounding and intervals): 26.8% to 26.3%.
- Round 3 (`round3/`, prefix `r3_`, run after v3.1 was frozen): post-hoc variants of the correction, learner
  regularisation and error diagnostics. Nothing was adopted, see the Round 3 section below.
- Round 4 (`round4/`, prefix `r4_`, stacking independent solutions, see the end of this file): the corrected
  LightGBM forecast stacked with the forecasts of two independent solutions with equal weights, 26.3% to 25.3%.
  Weights fitted on earlier origins were scored as well and rejected. The production pipeline now imports
  `celeris/models/stack.py` and `celeris/models/external.py` (which run the vendored code in `external/`), still
  nothing from `research/`.

The winning ideas were moved into the production package:

- pooled-growth features (`ei_features2`) are now `celeris/models/features_pooled.py`;
- the three-learner ensemble (`ei_gbm` specs `tw`, `twf2`, `twf2b`) is now `celeris/models/ensemble.py`;
- the long-window level anchor (`ei_post`) is now part of `celeris/models/postprocess.py`.

Production also fixes one look-ahead issue the round-1 experiments shared: customer-switch features and
pre-switch down-weighting now use only switches known at each origin (`Panel.switch_at`). Round-2 work used the
fixed code throughout.

Round-2 ideas adopted into production:

- the ten feature groups of `round2/r2f_features.py` are now `celeris/models/features_level.py`, and the second
  learner set with shifted training origins (`r2f_recipe.py`, START=2) is `celeris/models/ensemble_level.py`;
- the nested L1 post-correction of `round2/r2s_post.py` / `r2s_recipe.py` is `celeris/models/correction.py`.
  The production version fits the correction on the six-learner mean at quarterly calibration origins (the
  round-2 verifier measured quarterly ahead of semiannual in every fold, chosen nested);
- the zero threshold in the integer rounding and the Orion factor fitted on the model's own Nexon-strike
  forecasts (`round2/r2h_lastmile.py`) are `celeris/models/lastmile.py`.

Round-2 results, all 5-fold WAPE scored strictly nested:

| Idea | Result |
|---|---|
| Production v2 (reference) | 26.82% |
| Nested correction on the v2 ensemble | 26.49% |
| Level features + shifted origins, v2 post-processing | 26.47% |
| Six learners + nested correction (adopted, v3) | 26.35% |
| Re-weighting members, segment blends, LightGBM stacker on top | no gain, the stacker overfits (26.8-27.0%) |
| Fixed effects by region / customer / channel, error feedback by group | no gain (26.6-26.9%) |
| Sales-channel terms in the correction | +0.0002 for Aftermarket only, worse with more channels |
| Rounding rules, zero thresholds, integer post-processing | -0.0002 at best |
| Monotone constraints, linear trees, 1200 rounds, target re-scaling | within seed noise |
| Single feature groups added alone | only the macro / EV path groups help on their own |

What did not help (5-fold WAPE vs the single LightGBM at 27.3%):

| Idea | Result |
|---|---|
| L1 / median objective with linear weights | 27.6%, more negative bias |
| log1p target with L2 loss | 27.6% |
| Two-part model (order probability x size) | worse on fold 1 (28.1%) |
| Recency-weighted training origins | no gain |
| Family x channel macro adjustment | 27.3%, worse than family level |
| Full-strength macro adjustment (shrink 1.0) | worse at SKU level than shrink 0.5 |

To run them, move a module back into `celeris/models/` (they import from the package with relative imports).

## Round 3: is anything left after v3.1?

v3.1 scores 26.32% nested (26.30% after integer rounding). Round 3 tested whether a variant could beat it. None did:
every change moved WAPE by less than the fold-to-fold spread, and the diagnostics explain why. The remaining error
is mostly demand noise, see "How close is this to the limit?" in `docs/METHODOLOGY.md`.

The post-hoc checks read the cached calibration frame (`r3_frame.py` builds it in `scratch/r3_cache/`), are scored
strictly nested (a calibration origin's actuals enter only once known at the forecast origin) and write their
tables to `scratch/r3_cache/expN.txt`.

| Idea | 5-fold WAPE (production 26.32%) |
|---|---|
| Correction strength by horizon bucket, by family, by size or intermittency (`r3_exp1.py`) | 26.32% to 26.38% |
| Recency-weighted calibration origins, half-life 12, 24 or 48 months | 26.31% to 26.32% |
| Aggregate-consistency penalties in the correction | 26.30% (aggregate errors higher) or 26.42% (aggregate errors lower) |
| Level anchors of other windows: 12, 36, 60, 84 months, exponentially weighted (`r3_exp2.py`) | 26.32% to 26.56% |
| Series trend-extrapolation signals (`r3_exp3.py`) | 26.30% to 26.37% |
| Intercept in the correction (`r3_exp5.py`) | 26.45% to 26.64%, last fold 0.5 pt worse |
| Uplift of the final forecast by 1%, 2%, 3% (`r3_exp5.py`, `r3_recent.py`) | 26.34%, 26.39%, 26.46% |
| Smoothing the forecast across horizons, 3 to 7 point filters (`r3_exp7.py`) | 1.9 to 3.0 pt worse: the yearly cycle is signal |
| Multipliers by forecast size, class and horizon, fitted leave-one-fold-out on the final forecast (`r3_exp10.py`) | 26.30% to 26.37%; the cell medians of actual / forecast are 0.94 to 1.05 |
| Median, trimmed or geometric mean instead of the mean of the six learners, before the correction (`r3_exp11.py`) | 26.77% to 26.79% against 26.78% |
| Blending the final forecast with each of the six baselines, weight chosen leave-one-fold-out by class (`r3_exp11.py`) | 26.32%: the chosen weight is 0 in every fold |
| Re-weighting base against level learners inside the correction: level only, 0.25 / 0.75, 0.10 / 0.90, without `ens_tw` (`r3_exp12.py`) | 26.30% to 26.34%, family-month 0.1 to 0.8 pt worse |
| Scale of the final forecast under other metrics (`r3_exp13.py`): WAPE, sMAPE and RMSLE are best at x1.00, RMSE at x1.04 (-0.4%), MAPE prefers lower | WAPE 26.32% at x1.00, 26.56% at x1.04 |

Learners (single base learner `tw`, LightGBM refits at held-out origins):

| Idea | Result |
|---|---|
| Tweedie power 1.2 / 1.5 / 1.8 (`r3_exp4.py`, two origins) | 27.09% / 27.05% / 27.29% |
| Volume exponent of the training weights 0 / 0.5 / 1 / 1.5 (`r3_exp8.py`, three origins) | 27.28% / 27.24% / 27.29% / 27.25% |
| Ten stronger-regularisation settings, larger min_data_in_leaf, lambda_l2 10, feature fraction 0.6 (`r3_exp6.py`, four origins) | best 26.95% against 27.13%: 0.1 to 0.4 pt better at three origins, equal at one |
| The same regularisation in all six learners, uncorrected means (`r3_exp9.py`, 2024-09 and 2025-03) | production six 26.35%, regularised six 26.34%, all twelve 26.33% |

Regularisation helps a lone learner and not the ensemble, which already averages the variance away, so the
production parameters stay.

Diagnostics: `r3_diag.py` looks for systematic structure in the residuals by segment, `r3_level_error.py` separates
the series-level 19-month error into noise and excess level error, `r3_acf.py` and `r3_acf2.py` measure the
autocorrelation of the log deviation (noise sd about 0.31, slow component sd about 0.14, about 0 by lag 18),
`r3_floor_sim.py` simulates the Kalman-filter limit (25.5% to 27%), `r3_shared.py` measures how much of the deviation
is shared inside groupings not yet pooled (SKU 0.31, channel 0.15, customer 0), `r3_recent.py` shows the bias at the
most recent origins is about -1% (why no uplift is applied) and `r3_final_mult.py` checks that the final correction
multipliers are modest (0.96 to 1.01 by family, 0.93 to 1.05 for 90% of rows).

## Round 4: stacking independent solutions

Round 3 was run before the stack existed, so its conclusion that nothing beats production concerned the
single-family recipe (v3, now the member `ours`). Round 4 stacked that forecast with the forecasts of two independent
solutions supplied to the team: Fable (a structural order-cycle model) and Astra (dynamic-factor and cadence models).
Their model code is vendored unchanged in `external/`. The adopted stack (`celeris/models/stack.py`) averages the four
forecasts with equal weights, so nothing is estimated. It scores 25.29% nested against 26.32% for v3, better in every
fold; see "The stacked forecast" in `docs/METHODOLOGY.md`. Weights fitted on earlier origins are the rejected
alternative: they stay in the code (`stack.FITTED = True`) and in the table below. `round4/r4_stack_variants.py`
scores the variants strictly nested (the weights of a fold are fitted on rows of earlier origins with target months
known at its origin) from the pipeline's own stack table and writes `scratch/r4_cache/stack_variants.txt`.

| Idea | 5-fold WAPE (v3: 26.32%, family-month 5.86%, region-month 5.20%, total-month 4.41%) |
|---|---|
| Equal weights, 0.25 each over the four members, no fitting (adopted) | 25.29%, family-month 5.40%, region-month 5.02%, total-month 4.71%, bias -4.5% |
| Weights fitted on row WAPE only | 25.33%, family-month 6.25%, region-month 5.91%, total-month 5.71%, bias -5.6%: aggregates worse than v3 (Astra dynamic factors under-forecasts by 10%), rejected |
| Weights fitted on row WAPE + 0.25 x family-month + 0.25 x total-month, the strengths of the correction (rejected) | 25.42%, family-month 5.24%, region-month 4.70%, total-month 4.29%, bias -3.8%: better aggregates, but a worse row WAPE than equal weights in every fold |
| Row WAPE by fold (2023-03 to 2025-03), equal weights against the penalised fitted weights | 26.03% / 25.61% / 25.08% / 24.78% / 25.02% against 26.09% / 25.77% / 25.15% / 24.93% / 25.20% |
| Stronger penalties, 0.5 and 1.0 | 25.49% and 25.56%; family-month 5.00% and 4.80%, region-month 4.42% and 4.20%, total-month 3.93% and 3.67% |
| Penalised fitted weights shrunk halfway toward equal weights | 25.34%, family-month 5.29%, region-month 4.83%, total-month 4.48%, bias -4.1%; row-only fitted weights shrunk halfway: 25.30% |
| A fitted global scale on top of the fitted weights, penalty 0.25 | 25.50%, family-month 4.63%, total-month 3.47%; row score worse, not adopted |
| Free non-negative coefficients, no sum-to-one constraint | the same optimum as the sum-to-one weights |
| Equal-weight subsets of the four members | all four 25.29%; without ours 25.33%; ours + Astra cadence 25.49%; ours + Fable structural 26.00% |
| Equal-weight subset without Astra dynamic factors (ours + Fable structural + Astra cadence), the bias-friendly alternative | 25.50%, family-month 4.50%, region-month 3.99%, total-month 3.45%, bias -2.6% |
| One more component at a time, in the nested row-WAPE stack of the earlier study: Fable GBM, Astra Lab_DirectHGB, ML (Astra GBM), AdaptiveCalendar, WithinContractTrend, DriverBank, CrossRegionTrend, Prediction, Astra Structural | each adds less than 0.05 pt (Fable GBM gets weight 0, ML adds 0.00 pt once Lab_Mixed is in); Lab_Mixed added 0.11 pt and was kept |
| Our nested correction on top of the equal-weight stack | 25.58%, worse than 25.29%: the external members already carry macro effects |

Equal weights are the adopted design because they scored a better row WAPE out of sample than the fitted weights in
every fold. The penalised fit buys better aggregates (family-month 5.24% against 5.40%, region-month 4.70% against
5.02%, total-month 4.29% against 4.71%) at a worse row WAPE (25.42% against 25.29%). The equal-weight subset without
Astra dynamic factors is the choice if bias and the aggregates matter more than the row WAPE.

Diversity across model families, not more tuning of one family, is what helped. The blended forecasts of the two
solutions (Fable: 0.7 structural + 0.3 GBM; Astra: 0.75 dynamic factors + 0.25 GBM) differ from ours and from each
other by 8.8% (ours vs Fable), 11.2% (ours vs Astra) and 12.7% (Fable vs Astra) of units at row level on the
backtest, while their errors share the order noise. The windows of the five folds overlap by 13 months, so the folds
are not independent evidence.
