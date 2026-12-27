import numpy as np
import pandas as pd
import pytest

from stock_scanner.backtest import flow


def universe(edge, periods=20, n=50, seed=3):
    """Stocks with the most foreign buying earn `edge` extra."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(periods):
        end = pd.Timestamp("2025-02-03") + pd.Timedelta(days=28 * k)
        for i in range(n):
            rows.append({"ticker": f"S{i}.JK", "start": end - pd.Timedelta(days=27), "end": end, "turnover": 1e9,
                         "ret": rng.normal(0, 0.05) + (edge if i < 10 else 0), "net": 1e8 * (1 if i < 10 else -1)})
    df = pd.DataFrame(rows)
    return df.drop(columns="net"), df[[*flow.KEY, "net"]]


@pytest.mark.parametrize("edge, status", [(0.05, "proven"), (0.0, "unproven")])
def test_finds_an_edge_only_when_there_is_one(edge, status):
    r = flow.judge(*universe(edge))
    assert (r["status"], r["periods"], r["trades"]) == (status, 20, 200)


def test_download_resumes_and_respects_the_limit(tmp_path):
    u, _ = universe(0, periods=1, n=5)
    store, asked = tmp_path / "f.csv", []

    def get(params):
        asked.append(params["ticker"])
        return {"net_foreign": 7}
    assert flow.download(flow.missing(u, flow.load(store)), store, 2, get, 0) == 2
    assert flow.download(flow.missing(u, flow.load(store)), store, 99, get, 0) == 3
    assert asked == ["S0", "S1", "S2", "S3", "S4"]
    assert flow.missing(u, flow.load(store)).empty


def test_universe_uses_only_the_past(tmp_path):
    days = pd.bdate_range("2024-12-02", periods=90)
    for i in range(3):
        c = np.linspace(100, 100 + i, 90)
        pd.DataFrame({"date": days, "open": c, "high": c, "low": c - 1, "close": c, "volume": 1e6 * (i + 1)}).to_parquet(tmp_path / f"S{i}.JK.parquet")
    u = flow.build_universe(tmp_path)
    assert u["start"].min() >= flow.FIRST_DAY
    assert (u.groupby("end").size() == 3).all()
    assert (days.get_indexer(u["end"]) - days.get_indexer(u["start"]) == flow.WINDOW - 1).all()
