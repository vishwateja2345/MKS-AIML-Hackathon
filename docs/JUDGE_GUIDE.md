# Judge walkthrough: where each requirement is met

This maps every Core, Advanced and Expert requirement in the brief to the file or view that meets it.
Paths are relative to the project root.

## 1. Cleaning

| Tier | Requirement | Where |
|---|---|---|
| Core | Profile all files | `outputs/dq/dq_report.json` (before and after profile for each of the 5 files); dashboard Data health |
| Core | Standardise labels and dates | `celeris/cleaning.py` normalisers. Regions 31 to 6, channels 17 to 4, customers 220 to 12, dates 667 to 94 |
| Core | De-duplicate | 2,946 exact copies dropped. 736 reloaded Record_IDs keep the latest Load_Timestamp (rule 2) |
| Core | One clean row per Date-SKU-Region | `outputs/clean/history_clean.parquet`; test `test_one_row_per_date_sku_region` |
| Advanced | Units x price = revenue | Revenue reconciles on 100% of rows after cleaning (97.9% before); test `test_revenue_reconciles` |
| Advanced | Unit and currency errors | Cents (x100), EUR (x0.89), packs of 10, power-of-ten units and revenue, negative units, zero prices |
| Advanced | Missing rows vs zeros | 982 missing months kept as missing (rule 3); blank units with the zero-order signature set to 0 |
| Advanced | Clean the indicators | Duplicate month, 2019 YoY stored as a fraction, PMI decimal shift, 5 gaps (`macro_clean.csv`) |
| Expert | Tested, one-command pipeline | `python run_pipeline.py` runs every stage and then pytest |
| Expert | Machine-readable data-quality report | `dq_issues.parquet` (one row per issue and record), `dq_summary.csv`, `dq_report.json` |

## 2. Anomalies

| Tier | Requirement | Where |
|---|---|---|
| Core | Flag outliers, separate errors from real events | `outputs/anomalies/anomaly_register.csv` with Category, Type, Reason, Action and `Is_Error` |
| Advanced | Structural breaks | Middle East & Africa entry, Helios capacity step (+21%), customer switches |
| Advanced | Early buying before price rises | Dec 2022 at 1.20x and Jan 2023 at 0.89x seasonal normal around the +9% rise; smaller rises show none |
| Advanced | Holidays | Holiday zeros repeat for the same series every year (Europe August, North America July) |
| Advanced | Stockouts and unconstrained demand | Recorded stockouts use Requested_Units. 1,067 unrecorded chip-shortage months are inferred. Backorder catch-up is removed |
| Expert | Ordering-cycle changes | `series_profile.csv`: cycle by year, 63 series change cycle |
| Expert | Customer switches, lost accounts | 23 switches and 16 lost accounts in the register and the planner exception list |
| Expert | Master data vs transactions | BSS-018 sells before its Launch_Date. PMP-004 has the wrong business unit in master. Both are flagged |

## 3. Features and drivers

| Tier | Requirement | Where |
|---|---|---|
| Core | Calendar features, lags, rolling stats, intermittency class | `celeris/models/features.py`; Syntetos-Boylan class in `series_profile.csv` |
| Advanced | Which indicator leads which family, at what lag | `outputs/drivers/macro_leadlag.csv`, `macro_best_lag.csv`; dashboard Macro drivers |
| Advanced | Event and lifecycle features | Event shares per month (day-level for Lunar New Year and Ramadan), price-increase pre-buy, months to EOL, age |
| Expert | Is the lag structure stable? | Early vs late periods and rolling 36-month windows in `macro_best_lag.csv`; `docs/DRIVERS.md` |
| Expert | The shift to electric vehicles | `outputs/drivers/ev_shift.csv`. In the forecast EV-only SKUs follow the EV adoption index and ICE-only SKUs move against it; EV-only backtest WAPE 25.8% (27.4% for the v3 forecast, 30.1% before the nested correction) |

## 4. Forecasting

| Tier | Requirement | Where |
|---|---|---|
| Core | 2 baselines + 1 better model, time-based backtest | Seasonal naive (36.7% WAPE) and 12-month MA (49.9%) vs the final model (25.3%); `backtest_metrics.csv` |
| Advanced | Intermittent-demand methods | Croston SBA and TSB benchmarked |
| Advanced | Global ML model | Ensemble of six global LightGBM learners across all 3,093 series, direct for horizons 1-19, with a correction whose strengths are fitted on earlier origins only (`celeris/models/recipe.py`). The final forecast stacks it with the Fable structural and the Astra dynamic-factor and cadence forecasts (independent solutions, code vendored in `external/`) with equal weights, so no weight is estimated (`celeris/models/stack.py`) |
| Advanced | Rolling-origin backtest, 19-month horizon | 5 origins, full 19 months each (`celeris/backtest.py`) |
| Expert | New launches with no history (Replaces_SKU) | PTC-029, PMP-020 and THM-012 use the predecessor level x launch ramp learned from 6 past replacements |
| Expert | EOL | Post-EOL test rows for PTC-005, PMP-003 and THM-001 are 0 (rule 5); test `test_no_sales_after_eol_or_before_launch` |
| Expert | Events in the forecast window | EV-062 Orion Driveline NA retooling scaled by the Nexon strike analogue (x0.17, fitted on our own backtest forecasts of the strike months and applied to our own forecast); holidays and price rises are features |
| Expert | P10/P50/P90 | `forecast_detail.*`. 80.7% of actuals fell inside P10-P90 out of sample (target 80%), and 80.4-81.7% in every size bucket |
| Expert | Forecasts add up across the hierarchy | Bottom-up integer reconciliation; test `test_hierarchy_adds_up` |

## 5. Dashboard

`python -m celeris.web`. One app with a shared filter bar (family, SKU, region, channel, customer).
History and forecast share one timeline with the forecast shaded. The guide is in `docs/DASHBOARD.md`.

| Required view | Part |
|---|---|
| Executive overview | Both |
| Data health | Training data |
| Demand explorer | Training data |
| Anomaly monitor | Training data |
| Forecast & accuracy | Prediction |

All seven optional views are built: macro lead/lag heatmap, what-if (PMI shock), procurement plan from P90,
lifecycle, stockouts and lost sales, planner exceptions, and data download.
