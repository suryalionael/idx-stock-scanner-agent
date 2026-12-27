import json

import numpy as np
import pandas as pd
import pytest

from stock_scanner import site_data
from stock_scanner.backtest.engine import COST, HOLDS, add_forward_returns


def bars(closes, opens=None):
    c = np.asarray(closes, float)
    o = np.asarray(opens if opens is not None else closes, float)
    return pd.DataFrame({"date": pd.bdate_range("2026-11-02", periods=len(c)), "open": o,
                         "high": np.maximum(o, c) + 1, "low": np.minimum(o, c) - 1, "close": c, "volume": 1e7})


def stock(**kw):
    return {"ticker": "AAAA.JK", "signal": "PRE_MARKUP", "quality_adjusted_score": 6.0, "final_status": "eligible",
            "trade_setup_status": "active", **kw}


def test_short_list_drops_losing_rules_and_failed_filters():
    good = stock()
    stocks = [good, stock(signal="BREAKOUT"), stock(final_status="excluded_fundamental"),
              stock(trade_setup_status="low_rr"), stock(signal="WATCH")]
    rules = {"BREAKOUT": {"status": "losing"}, "PRE_MARKUP": {"status": "unproven"}}
    assert site_data.short_list(stocks, rules) == [good]


def test_proven_rules_come_first():
    a, b = stock(quality_adjusted_score=9), stock(signal="BREAKOUT", quality_adjusted_score=6)
    rules = {"BREAKOUT": {"status": "proven"}, "PRE_MARKUP": {"status": "unproven"}}
    assert site_data.short_list([a, b], rules) == [b, a]


def test_track_record_counts_costs_and_mirrors_the_index():
    prices = {"AAAA.JK": add_forward_returns(bars([100, 110, 121], opens=[100, 100, 115]))}
    index = bars([1000, 1020, 1030], opens=[1000, 1000, 1025])
    archive = pd.DataFrame({"signal_date": prices["AAAA.JK"]["date"][:1], "ticker": "AAAA.JK", "signal": "BREAKOUT"})
    trades, daily = site_data.track_trades(archive, prices, index)
    out = site_data.track_summary(trades, daily)["BREAKOUT"]
    assert out["1"]["avg_return"] == pytest.approx(0.10 - COST)
    assert out["1"]["avg_ihsg"] == pytest.approx(0.02)
    assert out["1"]["curve"]["signal"] == [pytest.approx(100 * (1.10 - COST))]
    assert out["5"] == {"closed": 0, "open": 1}       # still running, not counted as a result


def test_next_session_skips_holidays():
    assert site_data.next_session(pd.Timestamp("2026-12-23")) == "2026-12-28"


def test_export_writes_valid_json(tmp_path):
    pub, perf, raw = (tmp_path / "data" / d for d in ("published", "performance", "raw"))
    for d in (pub, perf, raw):
        d.mkdir(parents=True)
    df = bars(np.linspace(100, 130, 38))              # last session 2026-12-23
    df.to_parquet(raw / "AAAA.JK.parquet")
    df.to_parquet(pub / "ihsg_recent.parquet")
    levels = {"cutloss": 120, "entry_low": 128, "entry_high": 130, "tp_low": 145, "tp_high": 155}
    row = stock(close=130.0, ma20=125.0, ma50=110.0, rsi14=float("nan"), vol_ratio_20d=2.0, **levels)
    (pub / "latest_scan.json").write_text(json.dumps({"scan_date": "2026-12-23", "generated_at": "x", "all_tickers": [row]}))
    rule = {"status": "unproven", "hold_days": 20}
    (pub / "backtest.json").write_text(json.dumps({"rules": {"PRE_MARKUP": rule}}))
    (perf / "signals_archive.csv").write_text("signal_date,strategy,ticker,signal\n2026-11-03,swing,AAAA.JK,PRE_MARKUP\n")
    out = tmp_path / "out"
    site_data.export(tmp_path, out)

    def strict(name):
        def no_constants(x):
            raise AssertionError(f"{x} is not valid JSON")
        return json.loads((out / name).read_text(), parse_constant=no_constants)

    today = strict("today.json")
    assert [p["ticker"] for p in today["picks"]] == ["AAAA"]
    assert today["picks"][0]["levels"] == levels
    assert today["earlier"] == {"running": [], "ended": [], "summary": {"closed": 0, "missed": 0, "wins": 0, "avg_return": None}}
    assert (perf / "picks.csv").read_text().splitlines()[1].startswith("2026-12-23,AAAA.JK,PRE_MARKUP")
    assert strict("stock/AAAA.json")["past"][0]["r1"] is not None
    assert strict("track.json")["rules"]["PRE_MARKUP"][str(HOLDS[0])]["closed"] == 1
    assert {"stocks.json", "movers.json"} <= {p.name for p in out.iterdir()}
