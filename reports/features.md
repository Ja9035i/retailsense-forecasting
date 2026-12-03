# Feature table

Built by `python -m retailsense.features.build` into `data/processed/features.parquet` (about 6 s, 224 MB in memory).

- **Rows:** 2,952,774 = 3,000,888 training rows + 28,512 future rows (2017-08-16 to 08-31, no sales),
  minus a 43-day warm-up for 1,782 series.
- **Trainable rows:** 2,388,154. Not trainable: future days, days before a series' first sale, store closures.
- **Columns:** `date`, `sales` (target), `trainable`, and 30 features.

## The one rule
We forecast 16 days ahead, so a feature for day *d* may use **sales and oil only up to d - 16**.
Planned information (promotions, holidays, calendar) may be used up to *d* itself.

| Group | Features | Newest information used |
|---|---|---|
| Store and product | store_nbr, family, city, state, type, cluster | fixed |
| Past sales | lag_16, lag_21, lag_28, lag_35 | d - 16, 21, 28, 35 |
| Recent level and spread | mean_7, mean_28, std_28 | windows ending d - 16 |
| Promotion | onpromotion; promo_share_28 (previous 28 days) | d (planned) |
| Calendar | day_of_week, day_of_month, month, year, is_payday, is_day_after_payday, is_new_year, is_year_end_eve, is_earthquake | d |
| Holidays | national, regional (by state), local (by city), work_day, event | d (published calendar) |
| Oil | oil_price | d - 16 |

## Checks
- Test: changing all sales and oil after a cutoff leaves every feature up to cutoff + 16 unchanged
  (also run once on the real data: 2,924,262 rows identical).
- A deliberately planted one-day leak made 2 tests fail.
- 1,500 random real rows: `lag_16` and `mean_7` recalculated from raw sales, 0 mismatches.

## Things to remember
- Lag and rolling features are blank for some trainable rows (for example 27,365 for `lag_16`), mostly where
  the day looked back to is before launch or a closure. LightGBM accepts blanks; other models need a rule.
- The "dead series -> forecast 0" rule is **not** a column. It is applied at forecast time with
  `series_status(..., as_of=forecast date)` (Task 4 onwards).
- Assumption: promotions and the holiday calendar are known 16 days ahead.
- `is_earthquake` was not knowable in advance. It only labels April-May 2016 in history so that period does
  not distort the other effects; it is 0 in every evaluation window.
- Training start (all history or 2015-06-01) is still to be decided in Task 5.
