# EDA: what is wrong or unusual in the data, and what we do about it

Source: `notebooks/01_eda.ipynb` (every number below is printed there). Rules in code: `src/retailsense/data/validate.py`.
Data: 3,000,888 rows, 1,782 series (54 stores x 33 families), 2013-01-01 to 2017-08-15.

Integrity checks pass: no duplicate date-store-family rows, no blank values, no negative sales or promotion counts.
Raw files are never edited; each treatment is applied when features are built (Task 3 onwards).

## Issues and decisions

| # | Issue | Rows touched | Decision |
|---|---|---|---|
| 1 | 25 December is absent in 2013-2016 (stores closed) | 7,128 rows absent | Do not invent sales. Build lags by **date**, not by row position, so a gap cannot shift them. |
| 2 | Zero sales | 939,130 (31.3%) | Keep. Zero is real information; the `log1p` target handles it. |
| 3 | Rows before a series' first sale (not launched yet) | 556,208 | Leave out of training. |
| 4 | Never sold (53 series) or no sale in the last 90 days (31 series) | 141,456 | Forecast 0. The rule is recalculated at each forecast date, so backtests cannot peek. |
| 5 | Stores opening after January 2013 (8 stores) | covered by 3 | Same as 3. |
| 6 | Whole store has zero sales after it opened (601 store-days, 196 of them on 1 January) | 19,833 | Treat as closures: leave out of training. |
| 7 | **Blocks of near-empty months** before June 2015 (see below) | 142,398 in 3 families | Flagged. Task 5 compares training from 2015-06-01 against all history. |
| 8 | No promotion recorded before 2014-04-01 | 809,028 | Zero there may mean "not recorded". Promotion-lift analysis (Task 11) starts at 2014-04-01 or later. |
| 9 | Transferred holidays (12): the original date was a normal working day | 12 holiday-table rows | Drop the original row, keep the "Transfer" row. "Work Day" and "Event" rows are not days off. |
| 10 | Holidays are national (174), local (152) or regional (24) | whole table | Match local to the store's city and regional to its state (Task 3). |
| 11 | No oil price on weekends and some weekdays (525 of 1,688 calendar days) | 928,422 | Copy the last known price forward. Never fill from the future; 2013-01-01 stays empty. |
| 12 | April-May 2016 earthquake | 55,242 | Flag the period as a feature; do not delete it. |
| 13 | 1 January: almost everything closed | covered by 6 | Calendar feature. |

## Issue 7 in detail
PRODUCE sells about 3.2 million units in July 2014 but about 8-9 thousand in May, June and August 2014.
BEVERAGES moves between about 2.1 and 4.2 million in the same months, and HOME CARE between 0 and about 430 thousand.
Volumes stay at the higher level from mid-2015. The data has no field that explains this; our reading is that
it is a recording or catalogue problem, not demand. That is an inference, not a documented fact.
A model trained on those months could learn false drops.

## Patterns worth modelling (descriptive, not causal)
Median difference from the same weekday in the 4 weeks either side; 1 January excluded.

| Days | Difference | Number of days |
|---|---|---|
| Paydays (15th, month end) | +2.4% | 111 |
| Day after payday (16th, 1st) | +10.0% | 106 |
| All other days | -1.3% | 1,462 |
| National days off | +19.7% | 74 |
| 24 and 31 December | +33.0% | 8 |
| First week after the 2016-04-16 earthquake | +53.1% | 7 |

- Saturday and Sunday are clearly the biggest days; Thursday is the smallest.
- The payday effect shows up **the day after** payday more than on it, so features need both.
- In a typical series (2016 onwards, 1,573 series) promotion days sell 1.26x its other days. Promotions are not
  randomly assigned, so this is not the promotion's effect; Task 11 estimates that properly.
- Sales grow over the years, so the model needs recent level information (lags and rolling means).

## For human review (Checkpoint 1)
1. Issue 7: agree to test a 2015-06-01 training start?
2. Issue 4: is 90 days the right limit for calling a series dead?
