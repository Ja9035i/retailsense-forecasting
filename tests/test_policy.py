"""Order-up-to policies and the stock simulation, checked by hand on tiny examples."""

import numpy as np
import pandas as pd
import pytest

from retailsense.decision.policy import naive_targets, smart_targets
from retailsense.decision.simulate import kpis, simulate
from retailsense.models.baselines import markdown_table


def column(*values):
    return np.array(values, dtype=float).reshape(-1, 1)


def test_three_day_example_worked_by_hand():
    # Target 10, one day of waiting. An order placed after day t arrives on day t+2.
    result = simulate(column(4, 8, 5), column(10, 10, 10, 10), lead_time=1)

    assert result["sold"].ravel().tolist() == [4, 6, 4]
    assert result["lost"].ravel().tolist() == [0, 2, 1]
    assert result["stock"].ravel().tolist() == [6, 0, 0]
    assert result["ordered"].ravel().tolist() == [4, 6, 4]


def test_kpis_of_the_three_day_example():
    demand = column(4, 8, 5)
    result = simulate(demand, column(10, 10, 10, 10), lead_time=1)

    table = kpis(demand, result, holding_cost=1.0, stockout_cost=10.0)

    assert table["fill_rate"] == pytest.approx(14 / 17)
    assert table["stockout_rate"] == pytest.approx(2 / 3)
    assert table["days_of_cover"] == pytest.approx(2 / (17 / 3))
    assert table["total_cost"] == 6 + 3 * 10


def test_nothing_is_ordered_when_stock_is_above_the_target():
    result = simulate(column(1, 1), column(10, 2, 2), lead_time=0)

    assert result["ordered"].ravel().tolist() == [0, 0]
    assert result["stock"].ravel().tolist() == [9, 8]


def test_smart_target_is_the_forecast_plus_safety_from_the_gap():
    p50 = [np.full((16, 1), 10.0)]
    p90 = [np.full((16, 1), 13.0)]

    targets = smart_targets(p50, p90, cover=4, k=1.0)

    assert targets.shape == (17, 1)  # one before the first day, one after each day
    assert targets[0, 0] == pytest.approx(40 + np.sqrt(4 * 3**2))
    assert smart_targets(p50, p90, cover=4, k=0.0)[0, 0] == 40


def test_smart_target_never_reads_a_later_windows_forecast_early():
    first = np.arange(16, dtype=float).reshape(-1, 1)
    second = np.full((16, 1), 1000.0)

    targets = smart_targets([first, second], [first, second], cover=3, k=1.0)

    # After day 13 (row 14): days 14 and 15, then day 16 is unknown, so reuse day 9.
    assert targets[14, 0] == 14 + 15 + 9
    # After day 15 (row 16) the second window's forecast has just been made.
    assert targets[16, 0] == 3000


def test_naive_target_uses_only_sales_before_that_day():
    history = column(*range(1, 11))

    targets = naive_targets(history, first=5, days=3, cover=2, lookback=5)

    assert targets.ravel().tolist() == [6, 8, 10, 12]  # means 3, 4, 5, 6 times 2
    changed = history.copy()
    changed[7:] = 999
    assert naive_targets(changed, 5, 3, 2, 5)[:3].ravel().tolist() == [6, 8, 10]


def test_report_tables_accept_text_cells():
    table = markdown_table(pd.DataFrame({"cost": ["1,200"], "share": [0.5]}, index=["a"]))

    assert table.splitlines()[-1] == "| a | 1,200 | 0.500 |"
