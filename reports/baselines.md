# Baselines

Built by `python -m retailsense.models.baselines`. Three 16-day windows starting 06-29, 07-15 and 07-31 (2017); each model sees only sales before its window. Series dead at the window start are forecast 0. Lower is better. WAPE 0.150 means a 15% total miss.

## Average of the three windows

| model | rmsle | rmsle_without_dead | mae | wape |
|---|---|---|---|---|
| weekday_mean_4 | 0.466 | 0.476 | 70.853 | 0.149 |
| mean_28 | 0.483 | 0.493 | 108.123 | 0.226 |
| seasonal_naive | 0.552 | 0.564 | 80.885 | 0.170 |
| last_value | 0.618 | 0.631 | 160.868 | 0.338 |

**Bar to beat: `weekday_mean_4`, RMSLE 0.466.**

## RMSLE by window

| model | 06-29 | 07-15 | 07-31 |
|---|---|---|---|
| weekday_mean_4 | 0.425 | 0.443 | 0.531 |
| mean_28 | 0.459 | 0.469 | 0.522 |
| seasonal_naive | 0.518 | 0.521 | 0.617 |
| last_value | 0.605 | 0.588 | 0.659 |

## RMSLE by product family (average of windows, hardest first)

| family | weekday_mean_4 | mean_28 | seasonal_naive | last_value |
|---|---|---|---|---|
| SCHOOL AND OFFICE SUPPLIES | 1.018 | 0.966 | 1.070 | 0.943 |
| LINGERIE | 0.702 | 0.670 | 0.910 | 0.870 |
| GROCERY II | 0.654 | 0.650 | 0.797 | 0.833 |
| HARDWARE | 0.597 | 0.555 | 0.724 | 0.739 |
| CELEBRATION | 0.589 | 0.612 | 0.716 | 0.837 |
| MAGAZINES | 0.568 | 0.557 | 0.690 | 0.697 |
| AUTOMOTIVE | 0.562 | 0.550 | 0.699 | 0.715 |
| BEAUTY | 0.557 | 0.561 | 0.668 | 0.733 |
| SEAFOOD | 0.549 | 0.560 | 0.678 | 0.750 |
| HOME AND KITCHEN I | 0.542 | 0.529 | 0.627 | 0.686 |
| LIQUOR,WINE,BEER | 0.539 | 0.711 | 0.630 | 0.828 |
| LADIESWEAR | 0.528 | 0.578 | 0.624 | 0.772 |
| PET SUPPLIES | 0.523 | 0.516 | 0.652 | 0.722 |
| PLAYERS AND ELECTRONICS | 0.517 | 0.512 | 0.641 | 0.717 |
| HOME AND KITCHEN II | 0.496 | 0.490 | 0.600 | 0.707 |
| HOME APPLIANCES | 0.468 | 0.433 | 0.524 | 0.513 |
| LAWN AND GARDEN | 0.442 | 0.452 | 0.541 | 0.601 |
| CLEANING | 0.361 | 0.375 | 0.464 | 0.558 |
| BABY CARE | 0.335 | 0.304 | 0.385 | 0.370 |
| EGGS | 0.321 | 0.412 | 0.391 | 0.547 |
| FROZEN FOODS | 0.296 | 0.392 | 0.364 | 0.494 |
| PREPARED FOODS | 0.288 | 0.306 | 0.349 | 0.407 |
| PERSONAL CARE | 0.270 | 0.334 | 0.320 | 0.482 |
| HOME CARE | 0.251 | 0.313 | 0.286 | 0.443 |
| BEVERAGES | 0.228 | 0.286 | 0.267 | 0.418 |
| POULTRY | 0.205 | 0.306 | 0.257 | 0.453 |
| MEATS | 0.198 | 0.310 | 0.236 | 0.445 |
| DELI | 0.188 | 0.252 | 0.229 | 0.386 |
| BREAD/BAKERY | 0.172 | 0.243 | 0.195 | 0.346 |
| GROCERY I | 0.172 | 0.237 | 0.200 | 0.348 |
| DAIRY | 0.156 | 0.245 | 0.171 | 0.341 |
| PRODUCE | 0.143 | 0.282 | 0.167 | 0.387 |
| BOOKS | 0.131 | 0.108 | 0.139 | 0.157 |
