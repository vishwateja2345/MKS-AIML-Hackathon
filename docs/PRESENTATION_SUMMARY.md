# Celeris Control Tower: summary for the jury

## The problem

Celeris sells about 600 SKUs in 7 families to customers in 6 regions. The task was to forecast monthly demand
from November 2026 to May 2028 for 58,219 SKU-region-months, from a messy ERP extract, and to give planners a
dashboard they can use.

## What we delivered

1. **A one-command pipeline**, `python run_pipeline.py`. It cleans the data, flags anomalies, analyses drivers,
   forecasts, writes the dashboard data, and then runs 100 tests.
2. **A submission** with one non-negative integer forecast for every test row.
3. **A 12-view control tower** (`python -m celeris.web`). It has shared filters, history and forecast on
   one timeline, and P10/P50/P90 ranges.
4. **Documentation** of every decision, mapped to every Core, Advanced and Expert requirement
   (`docs/JUDGE_GUIDE.md`).

## Five findings that shaped the solution

1. **Record_IDs run in order of SKU, region and month.** This recovered every blank region exactly and found
   982 months missing from the extract. Those months stay missing, never zero.
2. **Every error type falls into an exact pattern.** Prices in cents (x100), Europe Q1 2022 invoiced in EUR
   (x0.89), India H2 2021 recorded in packs of 10, and a 6% surcharge in H2 2022 that is real. After the fixes
   revenue reconciles on 100% of rows, against 97.9% before.
3. **The stockout file is incomplete.** It lists 69% of the chip-shortage months for Electrical Assemblies. The
   other months were just as constrained, so their unconstrained demand was estimated from the measured fill rate.
4. **Customers order on cycles, and the same customers stop for holidays every year.** Each series' own order
   pattern by calendar month is the model's most important feature.
5. **Demand follows the industrial cycle with a lead.** Hydraulic Systems follows PMI 2-4 months later and
   Electrical Assemblies follows new vehicle orders 2-3 months later. The indicator paths are known for the
   forecast window, so the forecast follows them. EV-only SKUs follow the EV adoption index.

## Accuracy

Backtest with 5 rolling origins, each scored on the full 19-month horizon at SKU x region x month:

| | WAPE |
|---|---|
| Best baseline (seasonal naive) | 36.7% |
| Our final model | **25.3%** |
| Planner level: family x month | **5.4%** |
| Planner level: total x month | **4.7%** |

The model beats the baseline in every fold, family, region, channel and demand class. The P10-P90 range holds
80.7% of actuals out of sample, close to the 80% target. The final forecast is an equal-weight stack of four forecasts.
Six global LightGBM learners are averaged, then corrected along each family's leading indicator, the EV adoption
index and each series' long-run level. Three more forecasts come from two independent solutions supplied to the
team: a structural order-cycle model (Fable) and a dynamic-factor and a cadence model (Astra). The strength of each
correction is learned from errors at earlier origins only, so every backtest fold is scored out of sample. The four
forecasts get equal weights, because weights fitted on earlier origins scored a worse row WAPE out of sample in
every fold.

## What makes it trustworthy

- **No look-ahead.** Tests perturb every future actual and check that no feature, correction signal, fitted
  coefficient or external forecast moves.
- **Every rule is enforced by a test.** One row per Date-SKU-Region, revenue = units x price, one price per SKU
  and year, nothing after EOL, the hierarchy adds up, and the submission matches test.csv row for row.
- **Errors are fixed and logged; real events are explained.** The anomaly register separates about 8,500 data
  errors from about 11,700 real events, and records the action taken on each.
- **The dashboard reads only pipeline outputs.** Nothing is typed in by hand.

## What a planner gets

- A forecast for every SKU, region, customer and channel, with ranges and a note explaining any rule applied.
  Notes cover a launch, an EOL, a lost account, or the Orion retooling in July-August 2027.
- A procurement plan to the P90 by quarter, with the safety buffer in units and dollars.
- A ranked exception list: lost accounts, large changes, known events, launches and EOLs.
- A what-if view to stress-test the plan, such as PMI down 3 points from any month.
