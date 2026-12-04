# ABC / XYZ segments

Built by `python -m retailsense.analysis.segments`. One segment per store-and-family series.

## Rules

- Segments use the 52 weeks before 2017-06-29 only, so they were known before the scored days.
- **ABC is by units sold, not revenue or profit:** the data has no prices. A cheap high-volume product ranks above an expensive slow one.
- A: biggest series making up the first 80% of units; B: up to 95%; C: the rest, including series that sold nothing.
- XYZ: spread of weekly units divided by their average, counted from the first sale. X up to 0.5, Y up to 1.0, Z above that or fewer than 8 weeks of history.
- Units mix items and weights.

## Segments (1,782 series)

| segment | series | series_share | units_share |
|---|---|---|---|
| AX | 227 | 0.127 | 0.786 |
| AY | 7 | 0.004 | 0.015 |
| BX | 275 | 0.154 | 0.138 |
| BY | 13 | 0.007 | 0.007 |
| BZ | 10 | 0.006 | 0.004 |
| CX | 758 | 0.425 | 0.038 |
| CY | 269 | 0.151 | 0.008 |
| CZ | 223 | 0.125 | 0.004 |

## Forecast accuracy by ABC

| abc | wape | bias | rmsle | coverage |
|---|---|---|---|---|
| A | 0.104 | 0.002 | 0.168 | 0.718 |
| B | 0.132 | -0.006 | 0.188 | 0.754 |
| C | 0.232 | -0.056 | 0.451 | 0.825 |

## Stock simulation by ABC (assumed costs, see replenishment.md)

| abc | series | fill_rate | naive_fill_rate | stockout_rate | naive_stockout_rate | days_of_cover | naive_days_of_cover | cost_saved_percent |
|---|---|---|---|---|---|---|---|---|
| A | 234 | 0.975 | 0.965 | 0.119 | 0.121 | 0.425 | 0.676 | 33.995 |
| B | 298 | 0.970 | 0.952 | 0.111 | 0.129 | 0.479 | 0.704 | 34.265 |
| C | 1160 | 0.949 | 0.909 | 0.094 | 0.180 | 0.742 | 0.729 | 23.665 |

## Forecast accuracy by XYZ

| xyz | wape | bias | rmsle | coverage |
|---|---|---|---|---|
| X | 0.112 | -0.000 | 0.365 | 0.774 |
| Y | 0.168 | -0.034 | 0.490 | 0.831 |
| Z | 0.310 | -0.187 | 0.383 | 0.891 |

## Stock simulation by XYZ (assumed costs, see replenishment.md)

| xyz | series | fill_rate | naive_fill_rate | stockout_rate | naive_stockout_rate | days_of_cover | naive_days_of_cover | cost_saved_percent |
|---|---|---|---|---|---|---|---|---|
| X | 1260 | 0.974 | 0.962 | 0.105 | 0.160 | 0.443 | 0.682 | 33.373 |
| Y | 288 | 0.964 | 0.924 | 0.089 | 0.182 | 0.627 | 0.715 | 33.402 |
| Z | 144 | 0.851 | 0.798 | 0.086 | 0.158 | 0.562 | 0.611 | 21.872 |

## Forecast accuracy by combined segment

| segment | wape | bias | rmsle | coverage |
|---|---|---|---|---|
| AX | 0.104 | 0.002 | 0.168 | 0.715 |
| AY | 0.117 | -0.011 | 0.164 | 0.818 |
| BX | 0.129 | -0.003 | 0.185 | 0.750 |
| BY | 0.182 | -0.060 | 0.239 | 0.787 |
| BZ | 0.132 | -0.014 | 0.198 | 0.802 |
| CX | 0.208 | -0.034 | 0.448 | 0.800 |
| CY | 0.267 | -0.060 | 0.505 | 0.834 |
| CZ | 0.425 | -0.298 | 0.389 | 0.895 |

## Stock simulation by combined segment (assumed costs, see replenishment.md)

| segment | series | fill_rate | naive_fill_rate | stockout_rate | naive_stockout_rate | days_of_cover | naive_days_of_cover | cost_saved_percent |
|---|---|---|---|---|---|---|---|---|
| AX | 227 | 0.975 | 0.966 | 0.119 | 0.120 | 0.423 | 0.678 | 33.804 |
| AY | 7 | 0.981 | 0.941 | 0.092 | 0.170 | 0.504 | 0.598 | 41.550 |
| BX | 275 | 0.971 | 0.953 | 0.112 | 0.129 | 0.476 | 0.696 | 34.619 |
| BY | 13 | 0.936 | 0.926 | 0.090 | 0.127 | 0.540 | 0.861 | 26.679 |
| BZ | 10 | 0.985 | 0.954 | 0.090 | 0.133 | 0.492 | 0.712 | 45.157 |
| CX | 758 | 0.964 | 0.932 | 0.097 | 0.183 | 0.710 | 0.725 | 24.130 |
| CY | 268 | 0.955 | 0.886 | 0.089 | 0.185 | 0.977 | 0.836 | 27.724 |
| CZ | 134 | 0.764 | 0.697 | 0.086 | 0.160 | 0.607 | 0.546 | 16.963 |

## Reading these

- WAPE: total error as a share of units sold. Bias: positive means forecasting too much. Coverage: share of actual values inside P10-P90 (target 0.80).
- Accuracy covers every series; the simulation only those live in all three windows.
- Small segments rest on few series: do not read much into them.
