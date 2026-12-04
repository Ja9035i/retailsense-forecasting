# Replenishment: forecast-based ordering against a simple rule

Built by `python -m retailsense.decision.simulate`. **This is a simulation on assumed costs. It is not money any real shop saved.**

## Assumptions (made up, because the data has none of this)

- Orders are placed every evening and arrive after 2 full days.
- Holding one unit overnight costs 1; losing one unit of sales costs 10. These are cost units, not currency.
- Recorded sales stand in for demand. If a shelf was really empty, true demand was higher than we see.
- A customer who finds nothing leaves (no back-orders). Nothing spoils, shelves are unlimited, any quantity can be ordered, deliveries are never late.
- Shelves start filled to each rule's own first target.
- 1,692 series live in all three windows, 48 days.

## The two rules

- **Forecast rule:** middle forecast for the next 3 days plus k x the P90-P50 gap. k=1 was fixed in `params.yaml` before running this.
- **Naive rule:** average daily sales of the last 28 days x (3 + extra days). It sees sales up to yesterday; the forecasts use sales at least 16 days old.

## Results at cost ratio 10

|  | fill_rate | stockout_rate | days_of_cover | total_cost |
|---|---|---|---|---|
| forecast rule (k=1) | 0.973 | 0.100 | 0.450 | 29,510,625 |
| naive rule (+0 days) | 0.904 | 0.286 | 0.348 | 53,251,150 |
| naive rule (+0.5 days) | 0.960 | 0.163 | 0.683 | 44,179,218 |
| naive rule (+1 days) | 0.984 | 0.093 | 1.115 | 52,316,070 |
| naive rule (+2 days) | 0.995 | 0.039 | 2.084 | 87,300,035 |
| naive rule (+3 days) | 0.997 | 0.021 | 3.080 | 127,121,816 |
| naive rule (+4 days) | 0.998 | 0.013 | 4.080 | 167,619,520 |
| naive rule (+6 days) | 0.999 | 0.007 | 6.082 | 249,079,080 |

Against the **best** naive setting (+0.5 days, picked with hindsight), the forecast rule saves **33.2%** of total cost (a negative number means it costs more).

![stock against fill rate](figures/replenishment.png)

## Sensitivity: stock-out cost / holding cost

| cost_ratio | forecast_rule_cost | best_naive_cost | best_naive_buffer | saving_percent | best_k_in_hindsight | saving_with_best_k | winner |
|---|---|---|---|---|---|---|---|
| 1 | 19,490,106 | 18,109,790 | 0 | -7.622 | 0 | 33.417 | naive rule |
| 2 | 20,603,497 | 22,014,386 | 0 | 6.409 | 0 | 34.618 | forecast rule |
| 5 | 23,943,670 | 33,728,173 | 0 | 29.010 | 0 | 36.554 | forecast rule |
| 10 | 29,510,625 | 44,179,218 | 0.5 | 33.202 | 1 | 33.202 | forecast rule |
| 20 | 40,644,536 | 59,058,159 | 1 | 31.179 | 1.5 | 32.796 | forecast rule |
| 50 | 74,046,266 | 79,284,427 | 1 | 6.607 | 2.5 | 26.560 | forecast rule |
| 100 | 129,715,818 | 106,435,915 | 2 | -21.872 | 3 | 26.700 | naive rule |

The forecast rule with its fixed setting **loses** at cost ratio(s) 1, 100. `best_k_in_hindsight` shows what choosing the safety level to suit the costs could give; it is optimistic because it is picked on the days it is scored.

## Sensitivity: lead time

| lead_time | forecast_rule_cost | best_naive_cost | best_naive_buffer | saving_percent | best_k_in_hindsight | saving_with_best_k | winner |
|---|---|---|---|---|---|---|---|
| 1 | 21,538,738 | 38,499,724 | 0.5 | 44.055 | 1 | 44.055 | forecast rule |
| 2 | 29,510,625 | 44,179,218 | 0.5 | 33.202 | 1 | 33.202 | forecast rule |
| 4 | 46,233,176 | 52,459,272 | 0.5 | 11.868 | 0.5 | 14.467 | forecast rule |
| 7 | 67,358,851 | 68,812,101 | 0 | 2.112 | 0 | 8.367 | forecast rule |

## By typical daily sales

|  | series | fill_rate | stockout_rate | days_of_cover | total_cost |
|---|---|---|---|---|---|
| under 10 a day, forecast | 550 | 0.731 | 0.088 | 1.097 | 557,800 |
| under 10 a day, naive | 550 | 0.636 | 0.194 | 0.627 | 628,744 |
| 10 to 100, forecast | 455 | 0.953 | 0.097 | 0.976 | 1,143,614 |
| 10 to 100, naive | 455 | 0.905 | 0.176 | 0.818 | 1,404,823 |
| 100 to 1000, forecast | 475 | 0.972 | 0.107 | 0.491 | 6,277,844 |
| 100 to 1000, naive | 475 | 0.952 | 0.133 | 0.703 | 9,676,845 |
| over 1000, forecast | 212 | 0.974 | 0.127 | 0.423 | 21,531,368 |
| over 1000, naive | 212 | 0.965 | 0.122 | 0.675 | 32,468,807 |

Among sellers under 10 a day, 85% of the forecast rule's lost sales are in SCHOOL AND OFFICE SUPPLIES.

## Limits

- 48 days of one summer. Other seasons may differ.
- The forecast rule's highest fill rate tested is 0.991; the naive rule with a large buffer reaches 0.999. Where running out is extremely costly, the naive rule can win.
- Units are mixed (items and weights), and every product gets the same costs.
- Fresh food spoils; ignoring that favours holding more stock.
- The ranges cover big sellers and promotion days less well (see intervals.md), so their safety stock may be too small.
- Days past a forecast window reuse the same weekday a week earlier.
