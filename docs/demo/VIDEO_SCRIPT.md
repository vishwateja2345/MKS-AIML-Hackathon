# Control tower tour: script and click path

`Celeris_Demo.mp4` is the film about the project. This page is separate: the spoken script and the click path for a live screen recording of the dashboard's guided tour (press `g` in the app), for example to record the tour again with your own voice. The Time column is the pacing of an earlier recording of the tour (about five minutes).

## Record it again

1. Start the dashboard: `python -m celeris.web` (it opens http://127.0.0.1:8765/). A browser window of about 1440 x 810 fills a 1080p frame well.
2. Start your screen recorder (OBS, Xbox Game Bar, QuickTime), then press `g` in the app to open the guided tour. The panel at the bottom shows the caption for each step; `Next` moves on. The `Play` button advances on its own at about 2.6 words per second, close to a reading pace.
3. Read the "Say" column. Follow the "Do" column for the cursor moves. Keep each step as long as your speech.
4. Spoken forms: say "S K U", "P ten", "P ninety", "I S M", "E R P", "Light G B M". The title, findings and closing cards of the earlier recording are not part of the app: use the deck in `docs/presentation/` or skip them.

## Script

| Time | Screen | Do | Say |
|---|---|---|---|
| 0:00 | Title card | Full-screen slide, no clicks. | Celeris sells about 600 SKUs, in 7 families, to customers in 6 regions. The task: forecast monthly demand from November 2026 to May 2028, from a messy ERP extract, and give planners a dashboard they can act on. This is what we built. |
| 0:21 | Findings card | Full-screen slide, no clicks. | Five findings shaped the solution. First, record IDs run in order, which recovered every blank region and exposed 982 missing months. Second, every error type follows an exact pattern, so revenue now reconciles on every row. Third, the stockout file is incomplete, so we estimated the demand it hides. Fourth, customers order on cycles that repeat every year. Fifth, demand follows the industrial cycle with a lead, and the indicator paths are known for the forecast window. |
| 0:59 | 1. Executive overview | Start the app (`python -m celeris.web`), press `g` to open the guided tour. Leave the page as it is. | Celeris plans procurement and production from a monthly forecast for 3,093 SKU and region series. This control tower puts the cleaned history, the anomalies and a nineteen-month forecast on one timeline. |
| 1:15 | 2. History and forecast | Sweep the cursor over the chip-shortage months (2021 to 2022), then into the hatched forecast zone. Drag from 2023 to 2027 to zoom into that window, then double-click the chart to reset. | History runs from January 2019 to October 2026. Demand with stockouts corrected sits above what was shipped during the chip shortage. The hatched zone is the forecast, with its P10 to P90 range. Hover any month for the numbers, or drag to zoom into a window. |
| 1:38 | 3. Headline numbers | Point at the four tiles. | The forecast is 2.75 million units over nineteen months, up 2.2% on the last nineteen, worth about $2.46 billion at list price. |
| 1:50 | 4. Series map | Move over the map to show a tooltip. Hold Shift and drag a box around the large, growing series, then press Reset filters. | Every series is one point, volume against outlook. 65% of them are forecast to grow over the next twelve months. Click a point to filter, or hold Shift and drag to select a group. |
| 2:07 | 5. Data health | Scroll down slowly to show the issue table, then back up. | Data health. 41 issue types and 42,219 rows were fixed or flagged. Revenue now reconciles on every row, up from 97.9%, and missing months stay missing, never zero. |
| 2:23 | 6. Anomaly monitor | SKU ELA-008, North America. Switch off Real demand, Structural change, Data error and Unexplained so only Supply constraint is left. Sweep the chart, then scroll to the register. | The anomaly monitor separates errors from real events. Errors are fixed. Real events are kept and modelled. On this electrical assemblies SKU, the chip shortage shows up as supply constraint flags, each with a reason and an action. |
| 2:40 | 7. Demand explorer | Family Hydraulic Systems. Click the first row of the drill table three times: family to SKU to region to customer. Then scroll to the seasonality heat map. | The demand explorer drills from family to SKU to region to customer with the shared filters, and shows seasonality, zero months and ordering cycles for whatever is in scope. |
| 2:54 | 8. Stockouts and lost sales | Sweep over the shortfall chart. | Stockouts and lost sales. About 96 thousand units were asked for and never shipped. Recorded months come from the stockout file, the rest are inferred. |
| 3:06 | 9. Macro drivers | Scroll to the scrubber. Press Home, then the Right arrow three times to slide the indicator to a three-month lead. | Each family follows its own leading indicator. Hydraulic systems follow the ISM purchasing managers index about three months ahead. The scrubber slides an indicator against demand so you can see the lead. |
| 3:21 | 10. Backtest | Click Backtest. Sweep the chart, then scroll to the planner-level accuracy card. | The backtest scores five origins, each on a full nineteen-month horizon, out of sample. Error is 25.3% at SKU level, against 36.7% for seasonal naive, and 5.4% at family level. The P10 to P90 range covers 80.7% of actuals. |
| 3:43 | 11. The four models | Move down the list of models. | The final forecast averages four models with equal weights: our LightGBM ensemble and three models from two independent solutions. They make different errors, so the average beats each of them in every fold. |
| 3:58 | 12. What-if | Focus the shock slider. Press the Right arrow three times (no shock), then the Left arrow three times (minus three points). | The what-if view shifts an indicator from a chosen month. Drop the purchasing managers index by three points and the forecast moves through each family's measured sensitivity and lead. |
| 4:11 | 13. Procurement plan | Sweep the quarterly bars to show P90 by family. | Procurement plans to P90, which covers nine months in ten. The safety buffer is about 47% above P50 at SKU level, and much smaller for the portfolio as a whole. |
| 4:24 | 14. Planner exceptions | Click the second row to open the series drawer, move over its chart, close it with the X. | 161 series need a planner's judgement: lost accounts, large changes and known events, ranked by units at stake. Open any row to see the series and mark it reviewed. |
| 4:40 | 15. Search and themes | Press Ctrl+K, type `hydraulic`, press Enter. Press `t` for the light theme, `t` again for dark, then Reset filters. | One command rebuilds everything, and this dashboard reads only the pipeline outputs. Press Ctrl+K to search any view, filter or SKU. There is a light theme too. |
| 4:54 | Closing card | Full-screen slide, no clicks. | That is the Celeris control tower. The final forecast cuts the error of the best baseline from 36.7% to 25.3%. One command rebuilds every output, and 100 tests guard the business rules. Thank you. |

## Keys worth showing

`Ctrl+K` search, `1`-`9` views, `[` `]` previous and next view, `t` theme, `g` guided tour, `?` shortcut sheet, arrow keys move the crosshair on a focused chart, double-click resets a zoom.
