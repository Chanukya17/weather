# Model Evaluation Report — Weather LSTM

Generated automatically by `src/evaluate.py`.


## Overall Metrics (all 24 forecast hours)

| Target | Model | MAE | RMSE | R² |
|--------|-------|-----|------|----|
| temperature_2m (°C) | LSTM | 1.5693 | 1.9438 | 0.5359 |
| temperature_2m (°C) | Persistence | 2.3100 | 3.1639 | -0.2297 |
| temperature_2m (°C) | Seasonal-naive | 0.7498 | 1.0526 | 0.8639 |
|---|---|---|---|---|
| relative_humidity_2m (%) | LSTM | 6.5726 | 8.5790 | 0.7602 |
| relative_humidity_2m (%) | Persistence | 10.7776 | 14.5525 | 0.3099 |
| relative_humidity_2m (%) | Seasonal-naive | 6.2764 | 9.1247 | 0.7287 |
|---|---|---|---|---|
| wind_speed_10m (m/s) | LSTM | 0.7334 | 0.9157 | 0.6172 |
| wind_speed_10m (m/s) | Persistence | 1.0776 | 1.3881 | 0.1202 |
| wind_speed_10m (m/s) | Seasonal-naive | 0.7409 | 0.9698 | 0.5706 |
|---|---|---|---|---|

## Per-Horizon Metrics

### temperature_2m (°C)

| Horizon | Model | MAE | RMSE | R² |
|---------|-------|-----|------|----|
| 1h | LSTM | 1.5941 | 1.9631 | 0.5269 |
| 1h | Persistence | 0.5779 | 0.8182 | 0.9178 |
| 1h | Seasonal-naive | 0.7519 | 1.0565 | 0.8630 |
|---|---|---|---|---|
| 6h | LSTM | 1.7402 | 2.1631 | 0.4257 |
| 6h | Persistence | 2.5168 | 3.3127 | -0.3469 |
| 6h | Seasonal-naive | 0.7520 | 1.0566 | 0.8630 |
|---|---|---|---|---|
| 12h | LSTM | 1.5004 | 1.8385 | 0.5845 |
| 12h | Persistence | 3.3594 | 4.1075 | -1.0740 |
| 12h | Seasonal-naive | 0.7505 | 1.0540 | 0.8634 |
|---|---|---|---|---|
| 24h | LSTM | 1.6298 | 2.0487 | 0.4841 |
| 24h | Persistence | 0.7460 | 1.0462 | 0.8655 |
| 24h | Seasonal-naive | 0.7460 | 1.0462 | 0.8655 |
|---|---|---|---|---|

### relative_humidity_2m (%)

| Horizon | Model | MAE | RMSE | R² |
|---------|-------|-----|------|----|
| 1h | LSTM | 4.5310 | 5.9316 | 0.8856 |
| 1h | Persistence | 3.0856 | 4.3522 | 0.9384 |
| 1h | Seasonal-naive | 6.2837 | 9.1331 | 0.7287 |
|---|---|---|---|---|
| 6h | LSTM | 6.0982 | 7.9060 | 0.7967 |
| 6h | Persistence | 11.2165 | 14.8511 | 0.2827 |
| 6h | Seasonal-naive | 6.2865 | 9.1378 | 0.7285 |
|---|---|---|---|---|
| 12h | LSTM | 6.9410 | 8.9465 | 0.7391 |
| 12h | Persistence | 14.5136 | 17.8628 | -0.0401 |
| 12h | Seasonal-naive | 6.2796 | 9.1307 | 0.7282 |
|---|---|---|---|---|
| 24h | LSTM | 7.4028 | 9.6666 | 0.6948 |
| 24h | Persistence | 6.2660 | 9.1117 | 0.7288 |
| 24h | Seasonal-naive | 6.2660 | 9.1117 | 0.7288 |
|---|---|---|---|---|

### wind_speed_10m (m/s)

| Horizon | Model | MAE | RMSE | R² |
|---------|-------|-----|------|----|
| 1h | LSTM | 0.6519 | 0.8044 | 0.7044 |
| 1h | Persistence | 0.4097 | 0.5605 | 0.8565 |
| 1h | Seasonal-naive | 0.7412 | 0.9701 | 0.5701 |
|---|---|---|---|---|
| 6h | LSTM | 0.7597 | 0.9432 | 0.5937 |
| 6h | Persistence | 1.1269 | 1.4148 | 0.0858 |
| 6h | Seasonal-naive | 0.7411 | 0.9701 | 0.5701 |
|---|---|---|---|---|
| 12h | LSTM | 0.7493 | 0.9329 | 0.6029 |
| 12h | Persistence | 1.3814 | 1.6936 | -0.3086 |
| 12h | Seasonal-naive | 0.7410 | 0.9700 | 0.5707 |
|---|---|---|---|---|
| 24h | LSTM | 0.7470 | 0.9358 | 0.6001 |
| 24h | Persistence | 0.7403 | 0.9688 | 0.5714 |
| 24h | Seasonal-naive | 0.7403 | 0.9688 | 0.5714 |
|---|---|---|---|---|

## Baseline Comparison

- **temperature_2m**: LSTM MAE=1.5693 | Persistence=2.3100 ✅ | Seasonal-naive=0.7498 ❌
- **relative_humidity_2m**: LSTM MAE=6.5726 | Persistence=10.7776 ✅ | Seasonal-naive=6.2764 ❌
- **wind_speed_10m**: LSTM MAE=0.7334 | Persistence=1.0776 ✅ | Seasonal-naive=0.7409 ✅

## ⚠️ Improvement Suggestions

The LSTM does not beat at least one baseline on some targets. Recommended next steps:

1. **Bidirectional LSTM** — replace `LSTM` layers with `Bidirectional(LSTM(...))` for richer temporal context.
2. **GRU variant** — GRUs often converge faster with fewer parameters; try `GRU(128) → GRU(64)` as a drop-in replacement.
3. **Wider look-back** — increase `input_steps` from 72 → 168 h (1 week) to capture weekly seasonality.
4. **Additional features** — dew-point temperature, solar radiation, CAPE (convective available potential energy) from Open-Meteo.
5. **Attention mechanism** — add a temporal attention layer between the last LSTM and the Dense head.
6. **Multi-step target scaling** — use separate scalers per target to prevent dominant variables from biasing the shared Huber loss.
