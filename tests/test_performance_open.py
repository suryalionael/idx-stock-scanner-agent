"""Impossible opening prices are treated as missing."""
import pandas as pd
import pytest

from stock_scanner.pipeline.performance import clean_open, repair_opens


@pytest.mark.parametrize("prev, open_, high, close, expected", [
    (3790, 744.42, 3880, 3870, None),   # split-adjusted open on an unadjusted close (RAJA)
    (100, 135, 135, 120, 135),          # +35% is the IDX daily limit: legal
    (100, 110, 105, 104, None),         # open above the day's high
    (100, None, 105, 104, None),
    (100, 0, 105, 104, None),
])
def test_clean_open(prev, open_, high, close, expected):
    assert clean_open(prev, open_, high, close) == expected


def test_repair_opens_keeps_every_row():
    df = pd.DataFrame({"prev": [3790, 100], "open": [744.42, 101], "high": [3880, 105],
                       "close": [3870, 104], "status": ["evaluated"] * 2})
    out = repair_opens(df)
    assert len(out) == 2 and pd.isna(out["open"][0]) and out["open"][1] == 101
