"""End-to-end scan with a fake price source."""
import json
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
import yaml

from stock_scanner.pipeline import publisher, run_daily_scan

EVENING = datetime(2026, 12, 23, 18, 0)


class FakeMarket:
    def __init__(self, last="2026-12-23"):
        self.days = pd.bdate_range("2025-06-02", last)

    def fetch_single(self, ticker, start, end):
        rng = np.random.default_rng(sum(map(ord, ticker)))
        close = 1000 * np.exp(np.cumsum(rng.normal(0.002, 0.01, len(self.days))))
        df = pd.DataFrame({"date": self.days, "ticker": ticker, "open": close, "high": close * 1.01,
                           "low": close * 0.99, "close": close, "volume": 5_000_000, "adj_close": close})
        return df[(df.date >= start) & (df.date < end)].reset_index(drop=True)


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    (tmp_path / "u.csv").write_text("ticker,is_active\nAAAA.JK,true\nBBBB.JK,true\nCCCC.JK,true\n")
    off = {k: {"enabled": False} for k in ("news", "foreign", "shareholder", "fundamental")}
    path = tmp_path / "scanner_config.yaml"
    path.write_text(yaml.safe_dump({"base_dir": str(tmp_path), "universe_path": "u.csv", "enrichment": off}))
    monkeypatch.setattr(publisher, "export_ihsg_bundle", lambda **k: None)
    monkeypatch.setattr(run_daily_scan, "_prewarm_financials", lambda df: None)
    monkeypatch.setattr("stock_scanner.pipeline.run_daily_scan.run_performance", lambda: None)
    return path


def published(cfg):
    return json.loads((cfg.parent / "data/published/latest_scan.json").read_text())


def test_scan_publishes_the_session_that_just_closed(cfg):
    assert run_daily_scan.main(cfg, now=EVENING, fetcher=FakeMarket()) is True
    out = published(cfg)
    assert out["scan_date"] == "2026-12-23"
    assert len(out["all_tickers"]) == 3


def test_second_run_for_the_same_session_does_nothing(cfg):
    run_daily_scan.main(cfg, now=EVENING, fetcher=FakeMarket())
    assert run_daily_scan.main(cfg, now=datetime(2026, 12, 24, 5, 0), fetcher=None) is False


def test_late_price_source_fails_instead_of_publishing_old_prices(cfg):
    with pytest.raises(run_daily_scan.DataNotReady):
        run_daily_scan.main(cfg, now=EVENING, fetcher=FakeMarket(last="2026-12-22"))
    assert not (cfg.parent / "data/published/latest_scan.json").exists()


def test_stock_that_stopped_trading_never_signals(cfg):
    class OneHalted(FakeMarket):
        def fetch_single(self, ticker, start, end):
            df = super().fetch_single(ticker, start, end)
            return df[df.date <= "2026-12-22"] if ticker == "BBBB.JK" else df

    run_daily_scan.main(cfg, now=EVENING, fetcher=OneHalted())
    halted = next(t for t in published(cfg)["all_tickers"] if t["ticker"] == "BBBB.JK")
    assert halted["signal"] == "AVOID"
    assert halted["scalping_label"] == "NOT_SCALPING"
