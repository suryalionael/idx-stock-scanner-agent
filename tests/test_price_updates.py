"""Session targeting and price-history updates."""
from datetime import datetime

import pandas as pd
import pytest

from stock_scanner.pipeline import fetch_yfinance as fy
from stock_scanner.utils.trading_calendar import expected_market_date


class FakeFetcher:
    """Returns `prices` ({date: close}) for whatever range is asked."""

    def __init__(self, prices):
        self.prices, self.calls = prices, []

    def fetch_single(self, ticker, start, end):
        self.calls.append((start, end))
        return bars({d: c for d, c in self.prices.items() if start <= d < end}, ticker)


def bars(prices, ticker="AAAA.JK"):
    return pd.DataFrame([
        dict(date=pd.Timestamp(d), ticker=ticker, open=c, high=c, low=c, close=c,
             volume=1000, adj_close=c)
        for d, c in prices.items()
    ])


@pytest.mark.parametrize("now, session", [
    (datetime(2026, 12, 23, 18, 0), "2026-12-23"),   # evening: today has closed
    (datetime(2026, 12, 24, 1, 30), "2026-12-23"),   # late start, past midnight
    (datetime(2026, 12, 24, 10, 0), "2026-12-23"),   # market open: today not final
    (datetime(2026, 12, 19, 2, 0), "2026-12-18"),    # Friday's run slipping to Saturday
])
def test_target_session_survives_late_starts(now, session):
    assert str(expected_market_date(now)) == session


def test_fetch_range_includes_the_session_that_just_closed():
    assert fy.default_end_date(datetime(2026, 12, 23, 18, 0)) == "2026-12-24"
    assert fy.default_end_date(datetime(2026, 12, 23, 10, 0)) == "2026-12-23"


def test_update_appends_only_new_sessions(tmp_path):
    fy.save_raw("AAAA.JK", bars({"2026-12-21": 100, "2026-12-22": 101}), tmp_path)
    f = FakeFetcher({"2026-12-21": 100, "2026-12-22": 101, "2026-12-23": 105})
    out = fy.incremental_update("AAAA.JK", f, tmp_path, end="2026-12-24")
    assert out["close"].tolist() == [100, 101, 105]
    assert len(f.calls) == 1


def test_split_rebuilds_the_whole_history(tmp_path):
    fy.save_raw("AAAA.JK", bars({"2026-12-21": 1000, "2026-12-22": 1010}), tmp_path)
    f = FakeFetcher({"2026-12-21": 200, "2026-12-22": 202, "2026-12-23": 210})  # 1:5 split
    out = fy.incremental_update("AAAA.JK", f, tmp_path, end="2026-12-24")
    assert out["close"].tolist() == [200, 202, 210]
    assert fy.load_raw("AAAA.JK", tmp_path)["close"].tolist() == [200, 202, 210]


def test_failed_rebuild_never_mixes_price_bases(tmp_path):
    fy.save_raw("AAAA.JK", bars({"2026-12-21": 1000, "2026-12-22": 1010}), tmp_path)

    class Flaky(FakeFetcher):
        def fetch_single(self, ticker, start, end):
            return super().fetch_single(ticker, start, end) if not self.calls else pd.DataFrame()

    f = Flaky({"2026-12-21": 200, "2026-12-22": 202, "2026-12-23": 210})
    out = fy.incremental_update("AAAA.JK", f, tmp_path, end="2026-12-24")
    assert out["close"].tolist() == [1000, 1010]


def test_up_to_date_history_is_not_downloaded(tmp_path):
    fy.save_raw("AAAA.JK", bars({"2026-12-23": 100}), tmp_path)
    f = FakeFetcher({})
    fy.incremental_update("AAAA.JK", f, tmp_path, end="2026-12-24")
    assert f.calls == []
