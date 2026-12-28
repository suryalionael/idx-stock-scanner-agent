import json

import numpy as np
import pandas as pd
import pytest

from stock_scanner import ranking
from stock_scanner.backtest import ranking as bt


def store(tmp_path, profits, currency="IDR", equity=1000.0):
    """`profits`: {ticker: {year: net income}}"""
    for t, years in profits.items():
        annual = {f"{y}-12-31": {"net_income": n, "equity": equity, "assets": 2000.0, "shares": 100.0} for y, n in years.items()}
        (tmp_path / f"{t}.json").write_text(json.dumps({"ticker": t, "currency": currency, "annual": annual}))
    return ranking.load_reports(tmp_path)


def ranked(reports, day, price=10.0, rupiah=1.0):
    names = reports["ticker"].unique()
    return ranking.score(pd.Timestamp(day), pd.Series(price, index=names), pd.Series(True, index=names), reports, rupiah)


def test_a_report_is_not_used_before_may(tmp_path):
    reports = store(tmp_path, {"A": {2023: 10.0, 2024: 500.0}})
    assert ranked(reports, "2025-04-30").loc["A", "net_income"] == 10
    assert ranked(reports, "2025-05-01").loc["A", "net_income"] == 500
    assert ranked(reports, "2026-09-30").empty          # too old to mean anything


def test_better_companies_rank_higher(tmp_path):
    reports = store(tmp_path, {"GOOD": {2023: 100.0, 2024: 200.0}, "FLAT": {2023: 100.0, 2024: 100.0}, "LOSS": {2023: 100.0, 2024: -50.0}})
    assert list(ranked(reports, "2025-06-30").index) == ["GOOD", "FLAT", "LOSS"]


def test_no_earlier_year_is_neutral(tmp_path):
    reports = store(tmp_path, {"NEW": {2024: 100.0}, "OLD": {2023: 90.0, 2024: 100.0}})
    assert ranked(reports, "2025-06-30").loc["NEW", "growth_rank"] == 0.5


def test_dollar_reports_are_compared_in_dollars(tmp_path):
    reports = store(tmp_path, {"USD": {2024: 100.0}}, currency="USD")
    assert ranked(reports, "2025-06-30", price=150_000.0, rupiah=15_000.0).loc["USD", "earnings_yield"] == pytest.approx(0.1)


def market(n_days=700, n=60, edge=0.0, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2023-01-02", periods=n_days)
    names = [f"S{i:02d}" for i in range(n)]
    drift = np.where(np.arange(n) < 20, edge, 0.0)
    close = pd.DataFrame(1000 * np.exp(np.cumsum(rng.normal(0, 0.01, (n_days, n)) + drift, axis=0)), index=days, columns=names)
    return {"open": close.shift(1).fillna(1000.0), "close": close, "volume": close * 0 + 1e7}


@pytest.mark.parametrize("edge, status", [(0.001, "proven"), (0.0, "unproven")])
def test_finds_an_edge_only_when_there_is_one(tmp_path, edge, status):
    p = market(edge=edge)
    reports = store(tmp_path, {t: {y: (200.0 if i < 20 else 50.0) + y - 2022 + i / 100 for y in (2021, 2022, 2023, 2024)}
                               for i, t in enumerate(p["close"].columns)})
    r = bt.run(p, p["close"], pd.Series(1.0, index=p["close"].index), reports)
    assert r["status"] == status
    assert r["from"] == "2023-05-31"
    assert r["pool"] == 60


def test_returns_start_after_the_list_and_skip_broken_prices():
    p = market(n_days=80, n=2)
    ends = ranking.month_ends(p["close"].index)
    r = bt.monthly_returns(p, ends)
    days = p["close"].index
    i, j = days.get_loc(ends[0]) + 1, days.get_loc(ends[1]) + 1
    assert r.iloc[0, 0] == pytest.approx(p["open"].iloc[j, 0] / p["open"].iloc[i, 0] - 1)
    p["close"].iloc[i + 3:, 1] /= 5                       # a split nobody adjusted for
    assert np.isnan(bt.monthly_returns(p, ends).iloc[0, 1])


def test_costs_are_paid_only_on_what_was_replaced():
    ends = pd.to_datetime(["2024-01-31", "2024-02-29"])
    m = bt.follow({ends[0]: ["A", "B"], ends[1]: ["A", "C"]}, pd.DataFrame(0.0, index=ends, columns=list("ABC")),
                  {d: list("ABC") for d in ends})
    assert m["net"].tolist() == pytest.approx([-bt.COST, -bt.COST / 2])
