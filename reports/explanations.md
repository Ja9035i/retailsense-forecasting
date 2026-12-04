# Why the model predicts what it does (SHAP)

Built by `python -m retailsense.models.explain`. The model is the default LightGBM trained on all sales before 2017-08-16. Numbers below use 2,000 live rows of the next 16 days. Base value plus contributions matches the model's output (largest gap 9.8e-14).

![global importance](figures/explanations.png)

## All features, biggest first

| feature | mean_abs_shap | share |
|---|---|---|
| mean_7 | 0.987 | 0.370 |
| lag_21 | 0.393 | 0.147 |
| family | 0.259 | 0.097 |
| lag_16 | 0.242 | 0.091 |
| onpromotion | 0.222 | 0.083 |
| mean_28 | 0.144 | 0.054 |
| store_nbr | 0.080 | 0.030 |
| day_of_week | 0.070 | 0.026 |
| lag_35 | 0.066 | 0.025 |
| lag_28 | 0.040 | 0.015 |
| oil_price | 0.027 | 0.010 |
| year | 0.027 | 0.010 |
| std_28 | 0.026 | 0.010 |
| day_of_month | 0.025 | 0.009 |
| promo_share_28 | 0.019 | 0.007 |
| month | 0.012 | 0.005 |
| cluster | 0.009 | 0.004 |
| national_holiday | 0.006 | 0.002 |
| is_payday | 0.005 | 0.002 |
| is_day_after_payday | 0.004 | 0.001 |
| city | 0.003 | 0.001 |
| type | 0.002 | 0.001 |
| state | 0.001 | 0.000 |
| is_earthquake | 0.001 | 0.000 |
| event | 0.000 | 0.000 |
| is_year_end_eve | 0.000 | 0.000 |
| local_holiday | 0.000 | 0.000 |
| regional_holiday | 0.000 | 0.000 |
| work_day | 0.000 | 0.000 |
| is_new_year | 0.000 | 0.000 |

Sanity check: `onpromotion` ranks 5 and `day_of_week` ranks 8 of 30.

## Average promotion effect (percent)

|  | percent |
|---|---|
| no promotion | -3.267 |
| on promotion | 57.729 |

## Average day-of-week effect (percent)

|  | percent |
|---|---|
| Monday | -2.969 |
| Tuesday | -5.561 |
| Wednesday | -5.263 |
| Thursday | -6.417 |
| Friday | -0.816 |
| Saturday | 14.867 |
| Sunday | 12.173 |

## Examples

```
Store 1, BEVERAGES, 2017-08-20: forecast 1,099 units (typical row: 36)
- average daily sales over a recent week (2,225): +524%
- sales on the same weekday 3 weeks earlier (1,212): +75%
- 10 items on promotion: +64%
- product family: BEVERAGES: +64%
- average daily sales over recent 4 weeks (2,174): +27%
- all other features together: -20%
Percentages compare with a typical store, family and day. They multiply, they do not add, and they show what the model used, not what causes sales.
```

```
Store 1, PRODUCE, 2017-08-20: forecast 1,176 units (typical row: 36)
- average daily sales over a recent week (2,536): +557%
- sales on the same weekday 3 weeks earlier (1,179): +78%
- product family: PRODUCE: +63%
- 5 items on promotion: +41%
- average daily sales over recent 4 weeks (2,458): +22%
- all other features together: -3%
Percentages compare with a typical store, family and day. They multiply, they do not add, and they show what the model used, not what causes sales.
```

```
Store 1, BOOKS, 2017-08-20: forecast 0 units (typical row: 36)
- average daily sales over a recent week (0): -79%
- sales on the same weekday 3 weeks earlier (0): -46%
- sales 16 days earlier (0): -43%
- product family: BOOKS: -32%
- average daily sales over recent 4 weeks (0): -15%
- all other features together: -34%
Percentages compare with a typical store, family and day. They multiply, they do not add, and they show what the model used, not what causes sales.
```

## Limits

- SHAP explains the model, not the world: a push is not proof of cause.
- Related features (the lags and averages) share credit, so each looks smaller than their combined effect. The weekly pattern is also carried by the same-weekday lags, not only by `day_of_week`.
- Percentages are on sales + 1, so for very small sellers they overstate the change in units.
- Dead series are forecast 0 by a rule, so they have no drivers.
