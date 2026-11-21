# Demand drivers

Produced by `celeris/drivers.py` (`python -m celeris.drivers`). All files are in `outputs/drivers/`.

## Method

- **Fixed composition.** Family totals use only series active in every month, outside Middle East & Africa.
  That region opened in January 2022, so its ramp-up is not macro driven. Launches and EOLs inside the window
  would otherwise look like demand swings.
- **Unconstrained demand**, with one-off spikes capped (the training target).
- **Exclusions.** COVID months (Feb to Sep 2020) are left out of every fit. For Electrical Assemblies the chip
  shortage (Mar 2021 to Dec 2022) is left out too, because shipments were capped by supply.
- **Partial correlation.** Month-of-year effects and a linear trend are removed from both demand (log) and the
  indicator. The lag L means the indicator is measured L months before the demand month.
- **Stability.** Best lag in 2019-2022 vs 2023-2026, and in rolling 36-month windows stepped by 6 months.

## Which indicator leads which family

Leading indicator per family, chosen by partial R2 at leads of 0 to 6 months (`macro_sensitivity.csv`).

| Family | Leading indicator | Lead (months) | Elasticity per point | Partial R2 |
|---|---|---|---|---|
| Hydraulic Systems | ISM Manufacturing PMI | 3 | +2.6% | 0.84 |
| Electrical Assemblies | New Vehicle Orders Index | 2 | +2.1% | 0.76 |
| Precision Machined Parts | ISM Manufacturing PMI | 2 | +1.3% | 0.58 |
| Chassis & Structural | Fuel Price Index | 1 | -0.4% | 0.52 |
| Thermal Management | ISM Manufacturing PMI | 0 | +1.7% | 0.50 |
| Powertrain Components | New Vehicle Orders Index | 3 | +1.0% | 0.47 |
| Brake & Safety Systems | Auto Production YoY | 2 | +0.85% | 0.41 |
| All families | ISM Manufacturing PMI | 0-1 | +1.4% | 0.60 |

How to read it: one PMI point lower, three months earlier, means about 2.6% less Hydraulic Systems demand.
The dashboard's what-if view uses these elasticities and leads.

## Is the lag structure stable?

Partly. The direction is stable and the exact lead moves (`macro_best_lag.csv`, `macro_rolling_lags.csv`).

- **Stable:** Hydraulic Systems follows PMI with a 2-4 month lead in every window. Electrical Assemblies follows
  new vehicle orders at 2-3 months in every window where supply was not constrained. Powertrain and Precision
  keep their lead within one month between the early and late periods.
- **Drifting:** Hydraulic's lead shortens from 4 months (2019-2022) to 2 months (2023-2026). Brake's lead on
  auto production moves from 2 to 4 months.
- **Unstable:** Chassis and Thermal have no single dominant indicator. Their best lead jumps between 0 and 6
  months across windows, and long-lag correlations (9-12 months) only reflect the shape of the cycle.

For forecasting, the model re-estimates the indicator and lead for each family at every backtest origin using
only past data. How much of the measured effect to apply is itself fitted on the model's errors at earlier
origins; it comes out at about half, so a drifting lag does not get over-weighted.

## Seasonality and holidays

Seasonal index of monthly-ordering series, where 1.00 is the average month (`seasonality.csv`).

- Europe in August is 0.38. 39% of monthly European series ship nothing in August, and September catches up
  at 1.21.
- North America in July is 0.55. 34% ship nothing, and August catches up at 1.16.
- Asia Pacific in February (Lunar New Year) is 0.66.
- Latin America in December is 0.72, with 23% zero months.
- India in November is 0.88.

The holiday zeros come from the same series every year. When a series skipped August last year, it skipped it
the year before with 99% probability. The model therefore learns each series' own holiday pattern.

## Pre-buying before price increases

Total demand in Nov-Dec before each January increase and Jan-Feb after it, against seasonal normal
(`price_increase_effects.csv`).

| Increase | Nov-Dec before | Jan-Feb after | Pre-buy |
|---|---|---|---|
| +9.0% (2023, announced Nov 2022) | 1.12 | 0.92 | yes |
| +5.0% (2022) | 0.90 | 0.96 | no |
| +4.5% (2024) | 0.98 | 0.98 | no |
| +3.7% (2025, 2026) | 0.98-1.02 | 0.96-1.03 | no |

Only the large, announced increase triggered pre-buying. December 2022 alone ran at 1.20x normal, and January
2023 at 0.89x. The +4.5% increase in January 2027 is smaller than any increase that caused pre-buying, so no
pre-buy is built into the forecast.

## The shift to electric vehicles

| Measure | Value |
|---|---|
| EV-only share of demand | 0% in 2019, 3% in 2022, 9.2% in 2024, 9.8% in 2026 |
| Correlation of EV share with the EV adoption index | 0.97 |
| ICE same-SKU demand, 2019 to 2025 | -41% (-8.5% a year) |
| Universal same-SKU demand, 2019 to 2025 | +2% |
| Replacements of an ICE SKU | 8 of 9 by an EV or Universal successor |

EV demand tracks the EV adoption index closely, and the index flattens in 2025-2026. The forecast therefore
scales EV-only SKUs along the index path given for the forecast window. That path rises to 94.6 in early 2027
and eases to about 91.9 by May 2028. ICE-only SKUs move the other way. The strength of both effects is fitted on
the model's errors at earlier origins, using only data known at each origin.

## Event effects

Demand in scope during each event, against the same series' local level (6 months before and after,
`event_effects.csv`).

| Event | Effect |
|---|---|
| COVID lockdowns (EV-009 to EV-013) | 0.28x (India) to 0.69x (Asia Pacific) of normal |
| European summer shutdowns | 0.40-0.50x every year; partial catch-up in September |
| North American retooling | 0.47-0.74x every July |
| Lunar New Year | 0.61-0.74x in Asia Pacific |
| Chip shortage (EV-019) | shipments 0.79x while demand was 1.14x: a supply constraint, not a demand drop |
| Nexon strike (EV-038) | 0.22x for Nexon Europe in Oct-Nov 2023 |
| Helios second line (EV-052) | 1.28x, a permanent level shift |
| MEA market entry (EV-024) | ramp from zero in 2022 |
| ERP migration (EV-033), CRM upgrade, trade fair, rebrand | no measurable effect on demand |

The Orion Driveline retooling in July-August 2027 (EV-062) is in the forecast window. Its closest analogue is
the Nexon strike, so the forecast for Orion North America in those two months is scaled by that effect, measured
on the model's own backtest forecasts of the strike months (x0.17).
