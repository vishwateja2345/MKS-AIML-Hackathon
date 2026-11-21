# Output contract

Every pipeline stage writes under `outputs/`. The dashboard reads only these files. Load them through
`celeris/data.py` where a loader exists. Paths are relative to the project root. Months are `YYYY-MM` strings.
Keys are `Date`, `SKU_ID`, `Region`.

## Stage 1: cleaning (`celeris/cleaning.py`) - DONE

| File | Grain | Key columns |
|---|---|---|
| `outputs/clean/history_clean.parquet` (+ `.csv`) | Date x SKU x Region, each series' active span 2019-01..2026-10 | Date, Year, Month, Product_Family, Business_Unit, SKU_ID, SKU_Description, Customer_Name, Sales_Channel, Region, Units_Sold (NaN = unknown, never zero), Unit_Price_USD, List_Price_USD, Revenue_USD, Row_Status (`observed` / `missing_row` / `filled_from_stockouts`), Units_Status, Price_Flag, DQ_Issues, Record_ID, Load_Timestamp |
| `outputs/clean/sku_master_clean.csv` | SKU | master columns + Effective_Launch, Effective_EOL, First_Sale, Last_Sale |
| `outputs/clean/macro_clean.csv` | month 2019-01..2028-05 | Date, Year, Month, 8 indicators, Is_Forecast_Window |
| `outputs/clean/stockouts_clean.csv` | Date x SKU x Region (listed months only) | stockout columns, Fill_Rate_Pct (recomputed), Fill_Rate_Pct_Reported, Product_Family, Customer_Name, Sales_Channel, Units_Sold, Matches_History |
| `outputs/clean/events_clean.csv` | event | raw columns + Start_Month, End_Month, Day_Level, Scope_Customer, Scope_Region, Scope_Family, Scope_Channel |
| `outputs/clean/event_months.csv` | event x month | Event_ID, Date, Share_Of_Month, Event_Type, Scope_*, Description, In_Forecast_Window |
| `outputs/dq/dq_issues.parquet` (+ `.csv`) | issue x record | File, Issue_Type, Category, Severity, Action, Record_ID, Date, SKU_ID, Region, Field, Value_Before, Value_After, Rows |
| `outputs/dq/dq_summary.csv` | issue type | File, Category, Issue_Type, Action, Severity, Rows_Affected |
| `outputs/dq/dq_report.json` | - | files.{file}.before/after profiles, quality_before_after, issues_by_file, issues_by_category, issues, checks |

## Stage 2: anomalies and unconstrained demand (`celeris/demand.py`) - DONE

| File | Grain | Columns |
|---|---|---|
| `outputs/clean/demand_history.parquet` | same as history_clean | all history_clean columns + Event_IDs, Demand_Unconstrained, Stockout_Flag (`recorded` / `inferred` / `catch_up` / ``), Lost_Units, Backorder_In, Level (local level), Spike_Type, Dip_Flag, Demand_Model (training target), Model_Weight, Anomaly_Types |
| `outputs/anomalies/anomaly_register.csv` | flagged point or series event | Anomaly_ID, Date, SKU_ID, Region, Product_Family, Customer_Name, Sales_Channel, Category, Type, Units_Observed, Units_Expected, Reason, Action, Event_ID, Is_Error |
| `outputs/anomalies/series_profile.csv` | SKU x Region | SKU_ID, Region, Product_Family, Customer_Last, Channel_Last, Powertrain_Application, Lifecycle_Status, First_Month, Last_Month, Months_Observed, Zero_Share, Ordering_Cycle, Cycle_Last_12m, Cycle_Changes, Trailing_Zeros, Lost_Account, Customer_Switches, Last_Switch_Date, ADI, CV2, Intermittency_Class, Mean_Last_12m |
| `outputs/anomalies/anomaly_summary.json` | - | counts by category/type, unconstrained vs shipped totals, calibration numbers |

Category values: `Data error`, `Data gap`, `Supply constraint`, `Real demand`, `Structural change`, `Lifecycle`,
`Master data`, `Unexplained`. `Is_Error` is true for data errors (fixed) and false for real events.

## Stage 3: drivers (`celeris/drivers.py`) - DONE

| File | Columns |
|---|---|
| `outputs/drivers/macro_leadlag.csv` | Product_Family, Indicator, Lag (0-12), Period (`all`, `2019-2022`, `2023-2026`), Corr, N |
| `outputs/drivers/macro_best_lag.csv` | Product_Family, Indicator, Best_Lag, Best_Corr, Best_Lag_Early, Corr_Early, Best_Lag_Late, Corr_Late, Lag_Stable, Sign_Stable, Rolling_Lags, Lag_Range, Rolling_Sign_Share |
| `outputs/drivers/macro_rolling_lags.csv` | Product_Family, Indicator, Window_Start, Window_End, Best_Lag, Corr |
| `outputs/drivers/macro_sensitivity.csv` | Product_Family, Indicator, Lag, Elasticity (log-demand per indicator point), Std_Error, R2, Partial_R2, N, Is_Leading_Indicator, t_stat |
| `outputs/drivers/seasonality.csv` | Region, Product_Family (or `All`), Month, Seasonal_Index, Zero_Rate, N_Series |
| `outputs/drivers/ev_shift.csv` | Date, Powertrain_Application, Units, Share, Units_Same_SKU_Index, EV_Adoption_Index |
| `outputs/drivers/event_effects.csv` | Event_ID, Event_Type, Scope_Type, Scope_Value, Start, End, Description, In_Forecast_Window, Rows, Ratio_To_Level, Zero_Share, Ratio_Next_Month, Rows_Shipped, Ratio_To_Level_Shipped, Zero_Share_Shipped, Ratio_Next_Month_Shipped, Effect |
| `outputs/drivers/price_increase_effects.csv` | Year, Increase_Pct, NovDec_Before_Index, JanFeb_After_Index, Prebuy_Signal |
| `outputs/drivers/family_index.csv` | fixed-composition monthly family totals used by the analysis |
| `outputs/drivers/drivers_summary.json` | leading indicator by family, EV shift, pre-buy, event highlights |
| `outputs/drivers/feature_importance.csv` | Feature, Importance (gain share, written by the forecasting stage) |

## Stage 4: forecasting (`celeris/forecast.py` and `celeris/models/`) - DONE

| File | Columns |
|---|---|
| `outputs/backtest/backtest_predictions.parquet` | Origin, Date, h, SKU_ID, Region, Product_Family, Sales_Channel, Customer_Name, Intermittency_Class, Actual, one column per method, Final |
| `outputs/backtest/preds_<method>.parquet` | cached per-method backtest predictions (Origin, s, t, h, actual, pred) |
| `outputs/backtest/ext_fable.parquet`, `ext_astra.parquet` (+ `.json` fingerprint) | cached forecasts of the vendored Fable and Astra models at every calibration origin and the final origin (Origin, Date, h, SKU_ID, Region, then `Structural` or `DynamicFactors`, `Lab_Mixed`) |
| `outputs/backtest/backtest_metrics.csv` | Level (`Overall`, `Product_Family`, `Region`, `Sales_Channel`, `Horizon`, `Intermittency_Class`, `Origin`, `Family-month aggregate`, ...), Key, Method, WAPE, Bias, MAE, Actual, N |
| `outputs/forecast/forecast_detail.parquet` (+ `.csv`) | every test.csv column + P10, P50, P90, Method, Note, Intermittency_Class, Unit_Price_USD, Revenue_P10_USD, Revenue_P50_USD, Revenue_P90_USD |
| `outputs/forecast/forecast_aggregates.csv` | Level (`Total`, `Product_Family`, `Region`, `Sales_Channel`, `Family_Region`, `Customer_Name`), Key, Date, P10, P50, P90, Revenue_P50_USD, Sum_P10, Sum_P90 |
| `outputs/forecast/procurement_plan.csv` | Product_Family, SKU_ID, Region, Quarter, P50, P90, Unit_Price_USD, P90_Value_USD, P50_Value_USD, Safety_Buffer, Buffer_Value_USD |
| `outputs/forecast/exceptions.csv` | SKU_ID, Region, Product_Family, Customer_Name, Exception_Type, Detail, Units_At_Stake, Priority |
| `outputs/forecast/lifecycle_plan.csv` | SKU_ID, Role (`predecessor` / `successor`), Pair, Launch, EOL, Date, P50 |
| `outputs/forecast/forecast_summary.json` | headline numbers, backtest overall, stack weights by origin, interval coverage |
| `outputs/submission.csv` | Date, SKU_ID, Region, Units_Sold_Forecast (non-negative integer, one row per test row, test order) |
