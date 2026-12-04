# Promotion lift

Built by `python -m retailsense.analysis.promo_lift`.

## Conclusion

On days with at least one item on promotion, a store sold about **14% more** of that family than on comparable days (95% interval 13.0% to 15.6%). The placebo test found no large problem. Across the model choices below the figure ranges from 11% to 24%. **This does not describe the biggest families:** the 10 that sell most show only -0.7% to 2.9%, and several are on promotion nearly every day, leaving few normal days to compare. 6 of them pass the placebo test.

## Method

- Outcome: log of (sales + 1). Treatment: any item of the family on promotion that day.
- Main model removes: each store-family's level for each weekday and for each month, each family's level on each date, and local and regional holidays.
- Intervals: 95%, errors clustered by store-family.
- Placebo: add 'on promotion 7 days later' to the model. It cannot cause today's sales. Rule fixed in advance: passes if under 20% of the real effect in size.

## Why not just compare promotion days with other days

Within each series, promotion days sell **34%** more than other days. That mixes the promotion with season, weekday and growth.

## Overall, under different choices

| model | lift_percent | ci_low | ci_high | placebo_percent | placebo | rows |
|---|---|---|---|---|---|---|
| main model, from 2015-06-01 | 14.296 | 13.021 | 15.586 | 0.139 | passes | 1,325,138 |
| store-family and date effects only, from 2015-06-01 | 23.951 | 21.874 | 26.064 | 4.589 | fails | 1,325,138 |
| main model, from 2014-04-01 | 11.305 | 10.339 | 12.280 | 0.458 | passes | 1,943,920 |

Placebo for the main model passes: future-promotion effect +0.1% against +14.3% for today's promotion.

## The 10 families that sell most (main model)

| family | days_on_promo_percent | lift_percent | ci_low | ci_high | placebo_percent | placebo | rows |
|---|---|---|---|---|---|---|---|
| PERSONAL CARE | 78.317 | 2.861 | 1.737 | 3.997 | 0.060 | passes | 42,126 |
| BEVERAGES | 94.982 | 2.159 | 0.154 | 4.204 | 0.510 | fails | 42,126 |
| CLEANING | 90.801 | 2.018 | 0.845 | 3.204 | 0.101 | passes | 42,126 |
| DELI | 72.794 | 1.705 | 0.980 | 2.434 | 0.137 | passes | 42,126 |
| POULTRY | 31.183 | 1.613 | 0.901 | 2.329 | 0.002 | passes | 42,126 |
| GROCERY I | 97.541 | 1.442 | -1.410 | 4.376 | -0.198 | passes | 42,126 |
| MEATS | 36.127 | 1.078 | 0.182 | 1.982 | -0.004 | passes | 42,126 |
| BREAD/BAKERY | 74.636 | 1.011 | 0.380 | 1.645 | -0.328 | fails | 42,126 |
| DAIRY | 83.556 | -0.446 | -1.381 | 0.498 | -1.112 | fails | 42,126 |
| PRODUCE | 65.226 | -0.655 | -1.413 | 0.109 | -0.155 | fails | 42,126 |

## Second measure: doubling the number of items on promotion

Added after seeing the yes/no results above, so treat it as exploratory. `lift_percent` is the change in sales when (1 + items on promotion) doubles.

| family | lift_percent | ci_low | ci_high | placebo_percent | placebo | rows |
|---|---|---|---|---|---|---|
| all families | 8.563 | 7.812 | 9.319 | -0.216 | passes | 1,325,138 |
| PERSONAL CARE | 4.521 | 3.681 | 5.368 | -0.087 | passes | 42,126 |
| BEVERAGES | 2.604 | 1.929 | 3.283 | 0.185 | passes | 42,126 |
| CLEANING | 2.403 | 1.730 | 3.081 | 0.194 | passes | 42,126 |
| DELI | 3.435 | 2.721 | 4.154 | 0.098 | passes | 42,126 |
| POULTRY | 2.338 | 1.688 | 2.991 | 0.337 | passes | 42,126 |
| GROCERY I | 1.780 | 1.103 | 2.462 | 0.109 | passes | 42,126 |
| MEATS | 1.166 | 0.547 | 1.788 | -0.238 | passes | 42,126 |
| BREAD/BAKERY | 1.517 | 1.047 | 1.989 | -0.401 | fails | 42,126 |
| DAIRY | 0.819 | 0.205 | 1.436 | -0.968 | fails | 42,126 |
| PRODUCE | 0.339 | 0.026 | 0.652 | 0.118 | fails | 42,126 |

## Limits

- Promotions were chosen by the retailer, not at random. This is an adjusted association; only an experiment would prove cause.
- No prices or discount depth: one number covers very different offers.
- It does not measure sales taken from other products or from later days, so it is not the extra profit of a promotion.
- The percentage is on sales + 1, which overstates changes for very small sellers.
- Stores are treated as independent beyond what the date effects remove.
