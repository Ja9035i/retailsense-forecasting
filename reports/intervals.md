# Prediction ranges (P10 / P50 / P90)

Built by `python -m retailsense.models.quantile`. Three LightGBM models (low, middle, high) on log1p(sales). A good range holds about 80% of actual values (P10-P90). Calibration: each window's range is widened or narrowed using only the errors of the 16 days before it. Quantiles are sorted so they never cross.

![coverage and an example](figures/intervals.png)

## Coverage by window (target 0.80, accepted 0.75 to 0.85)

| window | before | after | after_live_series | below_p10 | above_p90 | median_width | adjustment_q |
|---|---|---|---|---|---|---|---|
| 06-29 | 0.794 | 0.815 | 0.807 | 0.096 | 0.088 | 29.002 | 0.008 |
| 07-15 | 0.769 | 0.789 | 0.779 | 0.083 | 0.128 | 27.072 | 0.005 |
| 07-31 | 0.748 | 0.792 | 0.782 | 0.125 | 0.083 | 28.412 | 0.017 |

**3 of 3 windows are inside the accepted band after calibration.** Widths are in units. `adjustment_q` is on the log scale; negative means narrowed.

Middle forecast (P50) mean RMSLE: 0.390.

## Live series by promotion (all windows)

| promotion | coverage | below | above | median_width | mean_width |
|---|---|---|---|---|---|
| no promotion | 0.824 | 0.081 | 0.096 | 10.297 | 28.386 |
| on promotion | 0.747 | 0.138 | 0.115 | 114.111 | 305.289 |

## Live series by typical size

| size | coverage | below | above | median_width | mean_width |
|---|---|---|---|---|---|
| under 10 a day | 0.832 | 0.072 | 0.096 | 5.459 | 5.739 |
| 10 to 100 | 0.800 | 0.098 | 0.102 | 27.025 | 32.390 |
| 100 to 1000 | 0.761 | 0.127 | 0.112 | 110.308 | 135.587 |
| over 1000 | 0.711 | 0.176 | 0.112 | 683.219 | 861.689 |

## Live series by product family (lowest coverage first)

| family | coverage | below | above | median_width | mean_width |
|---|---|---|---|---|---|
| HOME CARE | 0.648 | 0.194 | 0.158 | 90.697 | 106.167 |
| BEVERAGES | 0.676 | 0.157 | 0.168 | 915.876 | 1103.827 |
| CLEANING | 0.686 | 0.166 | 0.149 | 357.260 | 433.590 |
| PRODUCE | 0.729 | 0.205 | 0.066 | 420.346 | 566.107 |
| PERSONAL CARE | 0.735 | 0.131 | 0.134 | 96.395 | 113.068 |
| GROCERY I | 0.742 | 0.141 | 0.117 | 976.787 | 1188.754 |
| DAIRY | 0.762 | 0.183 | 0.055 | 185.815 | 223.084 |
| GROCERY II | 0.767 | 0.073 | 0.160 | 23.313 | 29.430 |
| BOOKS | 0.773 | 0.198 | 0.029 | 0.506 | 0.601 |
| BREAD/BAKERY | 0.778 | 0.123 | 0.099 | 149.801 | 167.504 |
| DELI | 0.781 | 0.133 | 0.086 | 96.773 | 114.120 |
| MEATS | 0.790 | 0.085 | 0.125 | 103.472 | 138.823 |
| BEAUTY | 0.792 | 0.090 | 0.117 | 5.687 | 6.480 |
| POULTRY | 0.799 | 0.104 | 0.098 | 102.959 | 145.162 |
| HOME AND KITCHEN II | 0.799 | 0.074 | 0.128 | 20.260 | 25.841 |
| LADIESWEAR | 0.801 | 0.126 | 0.073 | 14.356 | 15.653 |
| CELEBRATION | 0.801 | 0.101 | 0.098 | 13.851 | 15.621 |
| LINGERIE | 0.802 | 0.093 | 0.105 | 9.411 | 10.026 |
| HOME AND KITCHEN I | 0.806 | 0.123 | 0.071 | 30.088 | 35.342 |
| PREPARED FOODS | 0.806 | 0.115 | 0.079 | 41.556 | 48.967 |
| PLAYERS AND ELECTRONICS | 0.806 | 0.092 | 0.101 | 9.709 | 11.201 |
| EGGS | 0.807 | 0.106 | 0.088 | 82.902 | 106.363 |
| AUTOMOTIVE | 0.810 | 0.088 | 0.102 | 8.012 | 8.796 |
| LIQUOR,WINE,BEER | 0.811 | 0.100 | 0.089 | 61.681 | 76.183 |
| FROZEN FOODS | 0.811 | 0.092 | 0.097 | 57.376 | 66.371 |
| MAGAZINES | 0.812 | 0.073 | 0.115 | 6.180 | 7.702 |
| PET SUPPLIES | 0.816 | 0.091 | 0.093 | 7.485 | 9.010 |
| SEAFOOD | 0.816 | 0.091 | 0.093 | 11.469 | 15.541 |
| LAWN AND GARDEN | 0.819 | 0.082 | 0.099 | 18.412 | 20.999 |
| SCHOOL AND OFFICE SUPPLIES | 0.829 | 0.039 | 0.132 | 2.176 | 13.798 |
| HARDWARE | 0.873 | 0.024 | 0.103 | 2.944 | 3.213 |
| BABY CARE | 0.886 | 0.016 | 0.097 | 1.034 | 1.168 |
| HOME APPLIANCES | 0.921 | 0.010 | 0.069 | 1.158 | 1.542 |

## Limits

- Coverage is an average. Single families or days can be far from 80%, see above.
- Big sellers and promotion rows are covered less well than the rest (see the tables): do not read their ranges as a true 80%.
- Some quantile models stopped at or near the max_rounds limit, so more trees might change them a little.
- Calibration assumes the next 16 days behave like the previous 16. A sudden change (a new season, a disaster) can break that.
- Dead series are forecast 0 with no range; they count as covered when they sell nothing.
