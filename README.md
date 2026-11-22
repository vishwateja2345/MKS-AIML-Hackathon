# Celeris Automobili Industrial: Demand Forecasting & Planning Control Tower

End-to-end pipeline and dashboard for the Celeris hackathon. It cleans the raw ERP extract, separates data
errors from real events, estimates unconstrained demand, forecasts November 2026 to May 2028 for every row of
`test.csv`, and serves a planning control tower built only from pipeline outputs.

**Submission:** `outputs/submission.csv` has 58,219 rows, one per test row in test order, with columns
`Date, SKU_ID, Region, Units_Sold_Forecast`. Forecasts are non-negative integers with no blanks.

**Quick start.** The repository includes the outputs, so the dashboard runs right after installing the packages (a
source-only zip has no data or outputs: put the supplied CSV files in `data/raw/` and run `python run_pipeline.py` once,
see Run below):

```bash
python -m pip install -r requirements.txt
python -m celeris.web          # builds the data pack from outputs/ and opens http://127.0.0.1:8765
```

[![Executive overview: click to watch the five-minute film](docs/screenshots/executive_overview.png)](docs/demo/Celeris_Demo.mp4)

The control tower has twelve views under shared filters (family, SKU, region, channel, customer), a search that
reaches any view, filter or SKU (Ctrl K), a series map, a what-if and a guided tour. See `docs/DASHBOARD.md`. Click
the screenshot to watch the five-minute film about the project (`docs/demo/Celeris_Demo.mp4`, 720p). The 1080p original
(246 MB) is attached to the [demo-film release](../../releases/tag/demo-film). A script and click path for recording the
guided tour yourself are in `docs/demo/VIDEO_SCRIPT.md`. The pitch deck (16 slides) is in `docs/presentation/` as pptx
and pdf. New to the project, or briefing an AI agent? Start with `PROJECT_CONTEXT.md`: the task, what was built and why,
the numbers, the decisions and the working rules.

## Results

Rolling-origin backtest: 5 origins (March 2023 to March 2025), each scored on the full 19-month horizon at
SKU x region x month, against unconstrained demand. WAPE = sum |actual - forecast| / sum actual.

| Method | WAPE | Bias |
|---|---|---|
| Seasonal naive (baseline 1) | 36.7% | -5.2% |
| 12-month moving average (baseline 2) | 49.9% | -4.5% |
| Seasonal moving average | 49.4% | -4.9% |
| TSB (intermittent demand) | 50.0% | -6.8% |
| Croston SBA (intermittent demand) | 50.2% | -10.4% |
| Damped ETS | 49.9% | -4.9% |
| Global LightGBM, single learner (production features) | 27.3-27.4% | -3.7% to -3.8% |
| Global LightGBM, single learner (+ level and macro-path features) | 26.8-26.9% | -5.2% to -6.8% |
| Previous recipe v2: 3 learners + fixed-strength macro, EV and level corrections | 26.8% | -3.6% |
| LightGBM ensemble + nested correction (v3, member of the final stack) | 26.3% | -4.1% |
| **Final (v4): equal-weight stack of the v3 forecast, Fable structural, Astra dynamic factors and Astra cadence models** | **25.3%** | **-4.5%** |

| Planner level (forecasts summed first) | Final WAPE | Seasonal naive |
|---|---|---|
| Family x month | 5.4% | 10.1% |
| Region x month | 5.0% | 8.8% |
| Total x month | 4.7% | 8.2% |

- The final forecast is the equal-weight average of four forecasts: the v3 forecast and three forecasts from two
  independent solutions supplied to the team, Fable (structural order-cycle model) and Astra (dynamic-factor and
  cadence models). Their model code is vendored unchanged in `external/`. The stack beats v3 by 1.0 points, in every
  fold. Equal weights scored a better row WAPE than weights fitted on earlier origins in every fold, so no weight
  is estimated.
- The final model beats the best baseline in every fold (24.8-26.0% vs 35.2-38.5%), every family, every region,
  every channel and every intermittency class. It also beats v3 in every family, region, channel, class and
  powertrain group.
- Every backtest fold is scored strictly out of sample: the correction strengths for a fold are fitted only on
  origins before it, with actuals known at that fold's origin. The stack uses equal weights, so no weight is
  estimated.
- WAPE rises from 24.2% one month ahead to 25.7% at month 19; every month lies between 24.1% and 26.3%.
- The P10-P90 band covered 80.7% of actuals on the last fold, with quantiles fitted only on earlier folds. The
  target is 80%, and coverage is 80.4-81.7% in every forecast-size bucket.
- Noise limits what one model family can reach. An oracle that knew each series' realised 19-month total would
  score about 24%, and a simulation of the measured noise (monthly sd 0.31 in logs plus a slower level drift with
  sd 0.14) puts the best achievable forecast of one family at roughly 25.5% to 27%. The stack reached 25.3%, at
  the lower edge of that range, so little is left to gain: every further component tried added less than 0.05
  points. Diversity across model families, not more tuning of one family, is what helped. See
  `docs/METHODOLOGY.md`, section 4, "How close is this to the limit?".

The breakdown by family, region, channel, horizon, intermittency class and fold is in
`outputs/backtest/backtest_metrics.csv`. The dashboard's Forecast and accuracy view reads the same file.

## Setup

Python 3.10 or newer (tested on 3.12). If your network blocks public PyPI, point pip at your organisation's package mirror.

```bash
python -m pip install -r requirements.txt
```

## Run

The raw CSVs are in `data/raw/`. One command runs every stage, then the tests:

```bash
python run_pipeline.py                 # clean -> anomalies -> drivers -> forecast -> web data -> tests
python run_pipeline.py --fresh         # recompute every backtest instead of reusing the cache
python run_pipeline.py --from forecast # restart at a stage
```

On a laptop with 8 cores the forecast stage takes about 40 seconds when the caches are present: the backtest,
calibration and final fit under `outputs/backtest/` (the final fit is reused only when its inputs and code are
unchanged) and the forecasts of the two external solutions (`ext_fable.parquet`, `ext_astra.parquet`, with a
fingerprint of the raw files and the vendored code). Recomputing the external forecasts adds about 4 minutes.
`--fresh` takes about 80 minutes plus about 4 minutes for the external forecasts: it refits all six learners at
21 origins (5 backtest, 15 more calibration, 1 final). LightGBM results depend slightly on
the thread count; the learners are pinned to 6 threads, so a `--fresh` run on a machine with fewer cores can differ
from the shipped submission by a fraction of a percent.

Start the dashboard:

```bash
python -m celeris.web                  # serves http://127.0.0.1:8765 and opens it
python -m celeris.web --offline control_tower.html   # one self-contained file that opens by double-click
```

The compiled app is in `web/dist/`, so Node is not needed. To change the interface, edit `web/src/` and run
`cd web && npm install && npm run build`.

Run the tests on their own (100 tests):

```bash
python -m pytest tests -q
```

## What is in the box

```
run_pipeline.py            one-command runner
celeris/config.py          paths, calendar constants, canonical labels
celeris/cleaning.py        stage 1  cleaning + machine-readable data-quality report
celeris/demand.py          stage 2  anomaly register, unconstrained demand, series profiles
celeris/drivers.py         stage 3  macro lead/lag, lag stability, sensitivities, seasonality, EV shift, events
celeris/panel.py           dense series x month panel shared by every model (with the leakage rule)
celeris/backtest.py        rolling-origin backtest harness and metrics
celeris/models/            baselines, two global LightGBM ensembles and their feature builders, the nested
                           correction, launch curve, structural model, stack.py (equal-weight stack, with the
                           fitted-weights alternative), external.py (runs the vendored external code), recipe
                           (the single definition of the final forecast)
celeris/forecast.py        stage 4  backtest, final forecast, lifecycle rules, intervals, reconciliation,
                           procurement plan, planner exceptions
external/                  model code of two independent solutions (Fable, Astra), vendored unchanged
celeris/webdata.py         stage 5  data pack for the control tower (outputs/web/), reconciled with the outputs
celeris/web.py             serves the control tower, writes the single-file offline build
web/                       control tower source (React, TypeScript, d3) and its compiled app in web/dist/
tests/                     normaliser unit tests + business-rule tests on every output + web data and browser tests
docs/                      methodology, drivers, dashboard guide, data findings, judge guide, output contract
research/                  archived model experiments from the parallel research workflow
outputs/                   every intermediate and final file
```

Key outputs (schemas in `docs/OUTPUT_CONTRACT.md`):

- `outputs/submission.csv`: the submission.
- `outputs/forecast/forecast_detail.*`: P10/P50/P90, method, note, price and revenue for every test row.
- `outputs/forecast/forecast_aggregates.csv`: reconciled totals by level with calibrated bands.
- `outputs/forecast/procurement_plan.csv`, `exceptions.csv`, `lifecycle_plan.csv`: planner outputs.
- `outputs/clean/history_clean.*`, `demand_history.parquet`: cleaned history and unconstrained demand.
- `outputs/dq/dq_issues.*`, `dq_summary.csv`, `dq_report.json`: data-quality report.
- `outputs/anomalies/anomaly_register.csv`, `series_profile.csv`: anomalies and series structure.
- `outputs/drivers/*`: macro lead/lag, sensitivities, seasonality, EV shift, event effects, feature importance.
- `outputs/backtest/*`: backtest predictions and metrics.

`docs/JUDGE_GUIDE.md` maps every Core, Advanced and Expert requirement to the file or view that meets it.

## Approach in brief

Full details are in `docs/METHODOLOGY.md` and `docs/DRIVERS.md`.

**Cleaning.** 42,219 issues across the five files are fixed or flagged and logged row by row. They include
duplicates, 7 date formats, a 2062 year typo, label variants, blank regions, missing rows, units in packs of
10, prices in cents or EUR, power-of-ten unit and revenue errors, and negative units. Record_IDs run in order
of SKU, region and month. That ordering recovers every blank region exactly. It also exposes 982 months missing
from the extract, which are kept as missing, never zero. Revenue now reconciles on every row, against 97.9% before.

**Errors vs real events.** The anomaly register has about 20,000 entries split into data errors (fixed) and
real events. Recorded and unrecorded stockouts are corrected to unconstrained demand. That adds 81,827 lost units
from the stockout file and 14,404 inferred for chip-shortage months missing from it. Backorder catch-up is removed
so demand is not counted twice. The pre-buy before the 9% price rise, one-off bulk orders and the Nexon strike
are kept in history but left out of the training target. Lost accounts, customer switches, ordering-cycle
changes, the Helios capacity step and the new Middle East & Africa region are handled as structural changes.

**Drivers.** Hydraulic Systems follows ISM PMI with a 2-4 month lead, Electrical Assemblies follows new vehicle
orders with a 2-3 month lead, and Brake follows auto production with a 2-4 month lead. The direction is stable;
the exact lead drifts by 1-2 months between 2019-2022 and 2023-2026. EV-only SKUs went from 0% to 10% of demand
in step with the EV adoption index (correlation 0.97). ICE SKUs fell 41% from 2019 to 2025.

**Forecast.** Six global LightGBM learners are trained on every series and forecast all 19 horizons directly.
Their average is the base forecast. Features cover lags, same-month history, each series' ordering pattern and
holiday zeros, events, lifecycle, pooled growth of related series and macro changes. Three of the learners also
see long-window levels and the macro and EV-index paths over the horizon, and train on origins shifted by one
month. A correction then follows. Its strengths are fitted on the ensemble's own errors at earlier origins
(2021-2026), using only actuals known at each origin:

- each family moves along its leading indicator path, which the macro file gives for the forecast window;
- EV-only SKUs follow the EV adoption index, and ICE-only SKUs move against it;
- each series' 19-month level is pulled toward its long-run seasonally adjusted level.

The corrected forecast is one of four members of a stack. The other three are a structural order-cycle model
(Fable) and a dynamic-factor and a cadence model (Astra), from two independent solutions supplied to the team.
Their model code is vendored unchanged in `external/`. The final forecast is the equal-weight average of the four.
No weight is estimated: out of sample, equal weights scored a better row WAPE than weights fitted on earlier
origins in every fold. Tests check that no demand after an origin moves the external forecasts.

Planned launches use the predecessor's regional level times a launch ramp learned from past replacements.
Post-EOL months and lost accounts are 0. The Orion Driveline retooling in July-August 2027 is scaled by the
effect of the Nexon strike on our own backtest forecasts (x0.17) and applied to the corrected LightGBM forecast
alone, because Fable and Astra carry their own shutdown assumptions. The submission is the integer P50:
model forecasts below 2.5 units a month become 0, because for such series the median month has no order; the
rest is rounded half up. All aggregates add up exactly to the SKU-region forecasts.

## How the work was done

The data profiling, cleaning rules and forecast design were done first by hand. Then two rounds of a parallel
research workflow ran agents on the same leak-free backtest harness. Round 1 (LightGBM tuning, level and bias
correction, ensembles) gave pooled-growth features, the first three learners and the level anchor (26.8%).
Round 2 (level features, nested post-correction, last-mile rounding and intervals) gave the level and
macro-path learners and the nested correction (26.3%). Every adopted idea was re-scored strictly nested and
checked by a test that perturbs all future actuals. A third round on the frozen model (correction variants, learner
regularisation, noise-floor diagnostics) found nothing better for that single-family recipe, because its remaining
error is mostly demand noise. A fourth round stacked two independent solutions supplied to the team (Fable's
structural model and Astra's dynamic-factor and cadence models) with the corrected LightGBM forecast (25.3%). Their
code is vendored unchanged in `external/`, run at every calibration origin and combined with equal weights, which
scored better out of sample than weights fitted on earlier origins. Tests perturb every demand value after an origin
and check that the external forecasts do not move. The rejected ideas are listed in `research/README.md`.

## Assumptions and limits

- Units_Sold equals demand except in stockout months. The forecast is unconstrained demand (rule 7).
- The brief does not name a scoring metric. The forecast is tuned for WAPE, the usual measure in demand planning.
  On the backtest the stack is also the best under sMAPE and RMSLE and within 0.6% of the best RMSE (scaling it up
  by 4% lowers RMSE by 0.6% and raises WAPE by 0.6%); only MAPE would prefer lower forecasts
  (`research/round3/r3_exp13.py`, which scores the final backtest forecast).
- The procurement plan values P90 units at selling price, because standard cost is not provided.
- About 1,100 dips have no matching event and are not in the stockout file. They are kept as demand and listed
  in the anomaly register for review.
- The what-if view applies linear macro sensitivities measured outside the pandemic months.
- The +4.5% price increase in January 2027 is smaller than any increase that caused pre-buying in the history,
  so no pre-buy is built into the forecast.
