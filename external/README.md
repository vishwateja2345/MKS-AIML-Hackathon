# External model code (vendored, unchanged)

Two members of the stacked recipe (recipe v4, `celeris/models/stack.py`) come from independent solutions to the same
problem that were supplied to the team. Their model code is copied here without changes; `celeris/models/external.py`
runs it in a subprocess (module names such as `model`, `panel` and `clean` would clash with this package) and caches the
continuous forecasts in `outputs/backtest/ext_*.parquet`.

| Folder | Solution | Used for | Entry point |
|---|---|---|---|
| `fable/fable_celeris/` | Fable | `Structural`: structural order-cycle model (level x regional and family seasonality x moving holidays x macro family index x EV effect x launch ramp x phase-out, orders accumulate the latent demand of the months since the previous order) | `fable/run_origins.py` |
| `astra/` | Astra | `DynamicFactors` (up to seven latent SKU-month factors across regions on top of macro, season, event and lifecycle effects) and `Lab_Mixed` (cadence model: probability of an order each month times a median order size) | `astra/run_origins.py` |

Only the forecasting code is vendored. The two entry points are small drivers written for this project: they reuse each
solution's own code path (Fable: `structure.fit_structure` and `structure.forecast`; Astra: `production.vint`,
`production.roster` and `race.fit`) and write one row per origin, series and month.

## No look-ahead

A forecast at origin `o` reads demand up to `o` only. Fable fits its structure on `D[:, :T0]` with `T0 = o + 1`. Astra's
`production.vint` rebuilds the data warehouse as known at `o` (`clean.py --through o --as-of <first day of o + 1>`), so later
ERP revisions never reach the fit. Macro paths, the events calendar, lifecycle dates and the customer and channel of each
forecast month are inputs, as in the real forecast; `test.csv` carries no customer change inside the forecast window. The test
`tests/test_stack_external.py` perturbs every raw demand value after an origin and checks that the forecasts do not move.

## Requirements

numpy, pandas, scipy and scikit-learn (already in `requirements.txt`; scikit-learn brings threadpoolctl). Astra's drivers pin
all numerical libraries to one thread, as its own `run.py` does, so the forecasts do not depend on the core count.

## Running

`python run_pipeline.py` reuses the caches. `python run_pipeline.py --fresh` recomputes them: Fable takes about 20 s, Astra
about 3.5 minutes with three worker processes (21 origins). To run a driver by hand:

```
python external/fable/run_origins.py --raw data/raw --out fable.parquet --origins 2024-03 2025-03 --final
python external/astra/run_origins.py --raw data/raw --work outputs/external/astra_clean --out astra.parquet \
    --names DynamicFactors Lab_Mixed --origins 2024-03 2025-03 --final
```
