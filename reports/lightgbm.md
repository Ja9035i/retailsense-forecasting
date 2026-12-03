# LightGBM

Built by `python -m retailsense.models.train`. One model for all 1,782 series on log1p(sales); settings in `params.yaml`; runs logged in MLflow (`mlflow.db`). Dead series are forecast 0. Lower is better.

## Choosing the training start (windows 05-28 and 06-13, before the scoring windows)

| model | 05-28 | 06-13 | mean_rmsle | mean_wape |
|---|---|---|---|---|
| all history | 0.387 | 0.384 | 0.385 | 0.120 |
| from 2015-06-01 | 0.392 | 0.386 | 0.389 | 0.122 |

**Chosen: all history.**

## Scoring windows against the best baseline

| model | 06-29 | 07-15 | 07-31 | mean_rmsle | mean_wape |
|---|---|---|---|---|---|
| lightgbm | 0.377 | 0.397 | 0.401 | 0.392 | 0.125 |
| weekday_mean_4 | 0.425 | 0.443 | 0.531 | 0.466 | 0.149 |

LightGBM beats the baseline in **3 of 3** windows. Trees used per window: 831, 600, 602.

## By store type

| type | rmsle | wape |
|---|---|---|
| A | 0.369 | 0.105 |
| B | 0.405 | 0.138 |
| C | 0.427 | 0.167 |
| D | 0.362 | 0.117 |
| E | 0.411 | 0.136 |

## Promotion or not

| promotion | rmsle | wape |
|---|---|---|
| no promotion | 0.442 | 0.146 |
| on promotion | 0.314 | 0.123 |

## By product family (RMSLE, average of windows, hardest first)

| family | lightgbm | weekday_mean_4 |
|---|---|---|
| GROCERY II | 0.635 | 0.654 |
| SCHOOL AND OFFICE SUPPLIES | 0.623 | 1.018 |
| LINGERIE | 0.619 | 0.702 |
| CELEBRATION | 0.542 | 0.589 |
| HARDWARE | 0.526 | 0.597 |
| MAGAZINES | 0.506 | 0.568 |
| AUTOMOTIVE | 0.498 | 0.562 |
| LADIESWEAR | 0.492 | 0.528 |
| SEAFOOD | 0.475 | 0.549 |
| BEAUTY | 0.471 | 0.557 |
| HOME AND KITCHEN I | 0.469 | 0.542 |
| PET SUPPLIES | 0.468 | 0.523 |
| LIQUOR,WINE,BEER | 0.462 | 0.539 |
| PLAYERS AND ELECTRONICS | 0.462 | 0.517 |
| HOME AND KITCHEN II | 0.429 | 0.496 |
| LAWN AND GARDEN | 0.406 | 0.442 |
| HOME APPLIANCES | 0.391 | 0.468 |
| EGGS | 0.299 | 0.321 |
| BABY CARE | 0.293 | 0.335 |
| CLEANING | 0.292 | 0.361 |
| PREPARED FOODS | 0.271 | 0.288 |
| FROZEN FOODS | 0.262 | 0.296 |
| PERSONAL CARE | 0.214 | 0.270 |
| HOME CARE | 0.212 | 0.251 |
| BEVERAGES | 0.209 | 0.228 |
| POULTRY | 0.194 | 0.205 |
| MEATS | 0.188 | 0.198 |
| DELI | 0.169 | 0.188 |
| BREAD/BAKERY | 0.159 | 0.172 |
| GROCERY I | 0.139 | 0.172 |
| PRODUCE | 0.138 | 0.143 |
| DAIRY | 0.136 | 0.156 |
| BOOKS | 0.123 | 0.131 |

## What the model relies on (last window's model)

| feature | share_of_gain |
|---|---|
| mean_7 | 0.689 |
| lag_21 | 0.186 |
| mean_28 | 0.028 |
| family | 0.019 |
| lag_35 | 0.016 |
| lag_28 | 0.010 |
| lag_16 | 0.009 |
| oil_price | 0.009 |
| month | 0.007 |
| day_of_month | 0.005 |
