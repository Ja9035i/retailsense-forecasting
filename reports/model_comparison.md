# Model comparison

Built by `python -m retailsense.models.compare`. Same three 16-day windows and metrics for every model; dead series are forecast 0. Lower is better. `seconds` is the wall time to fit and forecast all three windows on this machine.

## Tuning (windows 05-28 and 06-13 only, never the scoring windows)

| candidate | mean_rmsle |
|---|---|
| default | 0.385 |
| fewer_leaves | 0.389 |
| more_leaves | 0.388 |
| slower_learning | 0.387 |

**Picked: default** (settings in params.yaml).

## All 1,782 series

| model | 06-29 | 07-15 | 07-31 | mean_rmsle | mean_wape | seconds |
|---|---|---|---|---|---|---|
| lightgbm_default | 0.377 | 0.397 | 0.401 | 0.392 | 0.125 | 234.577 |
| weekday_mean_4 | 0.425 | 0.443 | 0.531 | 0.466 | 0.149 | 1.773 |
| mean_28 | 0.459 | 0.469 | 0.522 | 0.483 | 0.226 | 1.766 |
| seasonal_naive | 0.518 | 0.521 | 0.617 | 0.552 | 0.170 | 2.588 |
| last_value | 0.605 | 0.588 | 0.659 | 0.618 | 0.338 | 2.364 |

1. `lightgbm_default`: mean RMSLE 0.392
2. `weekday_mean_4`: mean RMSLE 0.466
3. `mean_28`: mean RMSLE 0.483
4. `seasonal_naive`: mean RMSLE 0.552
5. `last_value`: mean RMSLE 0.618

## Sample of 150 live series (the only place ETS is compared)

Drawn at random from series alive before the first window. For LightGBM, `seconds` is for training on all series.

| model | 06-29 | 07-15 | 07-31 | mean_rmsle | mean_wape | seconds |
|---|---|---|---|---|---|---|
| lightgbm_default | 0.375 | 0.397 | 0.392 | 0.388 | 0.122 | 234.577 |
| ets | 0.394 | 0.410 | 0.465 | 0.423 | 0.147 | 31.885 |
| weekday_mean_4 | 0.422 | 0.434 | 0.489 | 0.448 | 0.142 | 1.773 |
| mean_28 | 0.461 | 0.463 | 0.497 | 0.474 | 0.226 | 1.766 |
| seasonal_naive | 0.547 | 0.529 | 0.582 | 0.553 | 0.161 | 2.588 |
| last_value | 0.591 | 0.609 | 0.632 | 0.611 | 0.346 | 2.364 |
