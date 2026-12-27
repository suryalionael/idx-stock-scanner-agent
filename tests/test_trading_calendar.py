from datetime import date

import pytest

from stock_scanner.utils.trading_calendar import IDX_HOLIDAYS, is_trading_day


@pytest.mark.parametrize("d", [date(2026, 2, 18), date(2026, 4, 17), date(2026, 9, 14)])
def test_days_with_real_trading_are_open(d):
    assert is_trading_day(d)


@pytest.mark.parametrize("d", [date(2026, 4, 3), date(2026, 8, 25), date(2026, 12, 24),
                               date(2027, 3, 10), date(2027, 5, 18)])
def test_known_closures(d):
    assert not is_trading_day(d)


def test_next_year_is_filled_in():
    assert len(IDX_HOLIDAYS[2027]) >= 15
