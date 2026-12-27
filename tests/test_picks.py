import pandas as pd
import pytest

from stock_scanner import picks
from stock_scanner.backtest.engine import COST, add_forward_returns
from tests.test_site_data import bars

DAYS = pd.bdate_range("2026-11-02", periods=30)
T = "AAAA.JK"


def plan(day, close=100.0, **kw):
    return {"date": DAYS[day], "ticker": T, "rule": "PRE_MARKUP", "close": close, "buy_low": 98, "buy_high": 100,
            "target": 110, "stop": 95, **kw}


def follow(closes, plans, scale=1.0):
    df = add_forward_returns(bars([c * scale for c in closes]))
    return picks.follow(pd.DataFrame(plans), {T: df}, df["date"].iloc[-1])


def test_publishing_a_session_again_replaces_its_list(tmp_path):
    f = tmp_path / "picks.csv"
    row = {"ticker": T, "signal": "BREAKOUT", "close": 100, "entry_low": 98, "entry_high": 100, "tp_low": 110, "cutloss": 95}
    picks.record(f, DAYS[0], [row, {**row, "ticker": "BBBB.JK"}])
    picks.record(f, DAYS[1], [row])
    picks.record(f, DAYS[0], [row])
    assert picks.load(f)["date"].tolist() == [DAYS[1], DAYS[0]]
    assert len(picks.record(f, DAYS[2], [])) == 2


def test_each_ending():
    won = follow([100, 100, 105, 112], [plan(0)])[0]
    assert (won["state"], won["ended"], won["ret"]) == ("target", DAYS[3], pytest.approx(0.12 - COST))
    assert follow([100, 100, 94], [plan(0)])[0]["state"] == "stop"
    assert follow([100, 104, 105], [plan(0)])[0]["state"] == "missed"
    running = follow([100, 100, 103], [plan(0)])[0]
    assert (running["state"], running["days"], running["ended"]) == ("open", 2, None)
    assert follow([100] * 22, [plan(0)])[0]["state"] == "time"


def test_a_running_stock_is_not_counted_twice():
    assert len(follow([100, 100, 100, 100], [plan(0), plan(1)])) == 1
    again = follow([100, 100, 94, 94, 94], [plan(0), plan(2, 94.0, buy_high=95, stop=90)])
    assert [r["state"] for r in again] == ["open", "stop"]
    assert picks.summary(again)["closed"] == 1


def test_a_later_split_moves_the_published_prices():
    r = follow([100, 100, 103], [plan(0)], scale=2)[0]
    assert (r["state"], r["target"]) == ("open", pytest.approx(220))
