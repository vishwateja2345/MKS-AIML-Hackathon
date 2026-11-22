# Dashboard guide

The Celeris Control Tower is a web app with two parts that share the same filters.

- **Training data (2019-01 to 2026-10):** what happened, on the cleaned history, including unconstrained demand
  where stockouts were corrected.
- **Prediction (2026-11 to 2028-05):** what will happen, on the forecast, with P10/P50/P90 ranges.

## Run

```bash
python -m pip install -r requirements.txt      # once (use your package mirror if public PyPI is blocked)
python run_pipeline.py                         # once, builds outputs/ (the dashboard only reads those files)
python -m celeris.web                          # builds the data pack from outputs/, serves http://127.0.0.1:8765, opens the browser
```

`python -m celeris.web --offline control_tower.html` writes one self-contained file (about 12 MB, data inlined) that
opens by double-click, with no server and no network. The page uses no external fonts, scripts or services.

The compiled app is in `web/dist/`, so Node is not needed to run it. To change the interface, edit `web/src/` and
rebuild with `cd web && npm install && npm run build` (React 18, Vite, TypeScript and d3; no chart library).

## How it reads the outputs

`celeris/webdata.py` turns the pipeline outputs into a data pack in `outputs/web/`: `data.json` (dictionaries, tables,
headline facts) and `arrays.bin` (float32 arrays of series x month: history, forecast, backtest). The pack is rebuilt
when an input is newer. The browser loads it once and computes every figure from it, so filters, zoom and the what-if
respond at once. Nothing is typed in by hand; `tests/test_web.py` checks that the pack reconciles with the pipeline
files (forecast total, history demand, backtest WAPE).

## Moving around

- **Shared filters** in the bar under the title: product family, region, sales channel, customer and SKU. Every view
  applies them. The lists cascade, and each option shows how many series it leaves in scope. An empty filter means all.
- **Click to filter.** Rows in the mix and accuracy lists filter by family, region or channel. A point on the series map
  filters to that series. Hold Shift and drag on the map to select a group of series.
- **Search or jump** with Ctrl K (Cmd K on a Mac): views, filters and any of the 601 SKUs.
- **Timeline.** Drag on a chart to zoom, drag the window under the overview chart, double-click to reset. The crosshair
  follows the pointer on every chart, and the arrow keys move it when a chart has focus.
- **Links.** The address bar holds the view, the filters and the time window, so "Copy link" shares exactly what is on
  screen.
- **Guided tour.** The Play button in the sidebar (or the G key) walks through fifteen steps with a caption for each.
  `demo/Celeris_Demo.mp4` is a film about the project, and `demo/VIDEO_SCRIPT.md` has a script and click path for recording the tour yourself.
- Keys: 1 to 9 open a view, [ and ] step through views, T switches between the dark and light themes, ? lists the keys.

History and forecast always share one timeline. The forecast zone is hatched and starts at a dotted line labelled
"Forecast from Nov 2026"; the forecast is the orange line with its P10 to P90 range hatched around it.

## Views

| View | Part | What it shows | How a planner uses it | Source files |
|---|---|---|---|---|
| Executive overview | Both | Units and revenue from 2019 into the forecast on one timeline with event pins; 19-month forecast, revenue, next-12-month change, backtest WAPE and lost sales; the series map; mix by family, region and channel | The one-screen summary for a review meeting | `clean/demand_history.parquet`, `forecast/forecast_detail.parquet`, `forecast/forecast_aggregates.csv` |
| Data health | Training | Issues by type and file, rows affected, before vs after cleaning, validation checks, row-level issue log | Check that the history is trustworthy before planning on it | `dq/dq_report.json`, `dq/dq_summary.csv`, `dq/dq_issues.csv` |
| Demand explorer | Training | Drill-down family, SKU, region, customer; seasonality heat map; zero months; ordering cycle; powertrain mix; series profile | Understand a series before changing its forecast | `clean/demand_history.parquet`, `anomalies/series_profile.csv`, `clean/sku_master_clean.csv` |
| Anomaly monitor | Training | Flagged points on the demand series by category, with type, reason and action; errors vs real events; the register | See why a month looks odd and what was done about it | `anomalies/anomaly_register.csv` |
| Stockouts and lost sales | Training | Recorded vs inferred shortfall, lost units by reason, fill rate through the chip shortage, most affected series | Size what supply problems cost | `clean/stockouts_clean.csv`, `clean/demand_history.parquet` |
| Macro drivers | Training | Lead/lag heat map per family, a scrubber that slides an indicator against demand, lag stability, rolling leads, EV shift, features, event effects | Know which indicator to watch for each family | `drivers/*.csv` |
| Forecast and accuracy | Prediction | Forecast continuing history with P10-P90, or the five backtest forecasts against actuals; WAPE and bias by method, family, region, channel, horizon, fold and class | Judge how far to trust the forecast for a selection | `forecast/*`, `backtest/backtest_metrics.csv`, `backtest/backtest_predictions.parquet` |
| What-if: macro shock | Prediction | Shift an indicator by N points from a month; the forecast moves through each family's elasticity and lead | Stress-test the plan, e.g. PMI -3 | `drivers/macro_sensitivity.csv`, `forecast/forecast_detail.parquet` |
| Procurement plan (P90) | Prediction | P90 units by quarter and family, safety buffer (P90 - P50), value, SKU-region plan; CSV export | Plan purchases to cover 9 months in 10 | `forecast/forecast_detail.parquet`, `forecast/procurement_plan.csv` |
| Lifecycle | Prediction | Predecessor and successor forecasts around each EOL and launch, launch ramp, run-down, lifecycle table | Check transitions in the forecast window | `forecast/lifecycle_plan.csv`, `forecast/forecast_summary.json` |
| Planner exceptions | Prediction | Lost accounts, large changes, known events, EOL and launches, recent customer switches, wide ranges; a drawer with the series; reviewed marks kept in the browser | Work the list top down | `forecast/exceptions.csv` |
| Data download | Prediction | CSV export of history, forecast and anomalies in scope, backtest metrics, data-quality summary and the submission | Take the numbers into other tools | all of the above |

## Notes on the numbers

- **Demand vs shipped.** History shows two lines. Grey is shipped units as recorded. White (dark theme) or black
  (light theme) is unconstrained demand, which replaces shipments in stockout months with what customers asked for.
- **Ranges.** For the total, one family, one region, one channel, one customer, or one family-region pair, the
  P10-P90 band is calibrated on the backtest at that level. For other selections it is the sum of SKU-region
  ranges, which is wider. The caption under the chart says which.
- **Accuracy.** WAPE is sum |actual - forecast| / sum actual over SKU x region x month. Bias is sum (forecast -
  actual) / sum actual; negative means under-forecast. Accuracy figures follow the filters.
- **Customer and channel filters** use each series' current customer and channel.
- **Values.** Revenue uses list prices: the 2026 price, +4.5% from January 2027 and +4.0% from January 2028.
  Procurement values use selling price because standard cost is not in the data.

## Design

Quiet graphite surfaces with one signal-orange accent, kept for the forecast and the current selection. Type is
IBM Plex Sans with Plex Mono for figures, weights 400 and 500, bundled with the app. Colours that carry meaning (the
seven families, the anomaly categories) are drawn from one muted palette that stays distinguishable for colour-blind
readers; every chart is also labelled. Text meets WCAG AA contrast in both themes, controls are reachable by keyboard,
and motion is limited to short transitions that respect the reduced-motion setting.

## Testing

```bash
python -m pytest tests/test_web.py -q
```

The tests rebuild the data pack and check that it adds up (forecast total, history demand, backtest WAPE, hierarchy),
that the offline file is self-contained and, when Chrome and Playwright are installed, that every view renders under
several filter states without console errors.
