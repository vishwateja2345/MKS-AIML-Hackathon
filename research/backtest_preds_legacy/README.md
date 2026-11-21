# Legacy backtest predictions

Backtests of models that the final recipe does not use, moved out of `outputs/backtest/` so the pipeline folder
only holds what production reads.

| File | Model | Note |
|---|---|---|
| `preds_gbm_v1.parquet`, `preds_gbm_v2.parquet` | single global LightGBM learners (`celeris/models/gbm.py`) | made before the customer-switch look-ahead fix (`Panel.switch_at`); do not blend |
| `preds_structural.parquet` | level x seasonality x order-pattern model (`celeris/models/structural.py`) | made before the same fix; 33.2% WAPE |
| `preds_launch.parquet` | launch-curve model for young series (`celeris/models/launch.py`) | research only |

Round-2 research predictions are in `research/round2/backtest_preds/`.
