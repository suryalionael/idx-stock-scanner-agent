import numpy as np
import pandas as pd
import pytest

from stock_scanner.backtest import flow_history as fh


def write(path, close, buy=60.0, split_at=None, start="2020-01-01"):
    """One stock in the dataset's own layout; `split_at` turns one share into five."""
    n = len(close)
    raw = np.array(close, float)
    if split_at:
        raw[split_at:] /= 5
    previous = np.r_[raw[0], raw[:-1]]
    if split_at:
        previous[split_at] /= 5
    dates = pd.bdate_range(start, periods=n).strftime("%Y-%m-%d").to_list()
    dates[-1] += "T00:00:00"                       # the real files mix both forms
    pd.DataFrame({"date": dates, "previous": previous, "high": raw, "low": raw * 0.99, "close": raw, "volume": 100.0,
                  "value": raw * 99.5, "foreign_sell": 40.0, "foreign_buy": buy}).to_csv(path, index=False)
    return path


def test_a_split_does_not_look_like_a_crash(tmp_path):
    close = np.linspace(1000, 1200, 60)
    a = fh.read_stock(write(tmp_path / "A.csv", close))
    b = fh.read_stock(write(tmp_path / "B.csv", close, split_at=30))
    assert np.allclose(a["ret"].dropna(), b["ret"].dropna())
    assert a["ret"].notna().sum() == 40
    # bought at the next session's average price, sold 20 sessions after the signal
    assert a["ret"][0] == pytest.approx(close[20] / (close[1] * 0.995) - 1)


def test_net_buying_is_in_rupiah_over_the_window(tmp_path):
    a = fh.read_stock(write(tmp_path / "A.csv", [1000.0] * 30))
    assert a["net"].isna().sum() == 19
    assert a["net"].iloc[-1] == pytest.approx(20 * 20 * 995)
    assert a["net"].iloc[-1] / a["turnover"].iloc[-1] == pytest.approx(0.2)


@pytest.mark.parametrize("edge, status", [(0.004, "proven"), (0.0, "unproven")])
def test_whole_run_finds_only_a_real_edge(tmp_path, monkeypatch, edge, status):
    monkeypatch.setattr(fh, "MIN_STOCKS", 10)
    rng = np.random.default_rng(1)
    stocks = []
    for i in range(50):
        moves = rng.normal(0, 0.01, 600) + (edge if i < 10 else 0)
        stocks.append(fh.read_stock(write(tmp_path / f"S{i}.csv", 1000 * np.cumprod(1 + moves), buy=90.0 if i < 10 else 10.0)))
    every = pd.concat(stocks, ignore_index=True)
    stray = every.head(1).assign(date=pd.Timestamp("2020-01-04"))
    r = fh.run(pd.concat([every, stray], ignore_index=True))
    assert r["status"] == status
    assert r["periods"] == 29
    assert r["first_half"]["periods"] + r["second_half"]["periods"] == 29
