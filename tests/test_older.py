import numpy as np
import pandas as pd
import pytest

from stock_scanner.backtest import older


def write(folder, n_stocks=40, n=900, calm_edge=0.0, seed=0):
    """Stocks S0..S9 are calm. `calm_edge` is what they gain extra per day."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2009-01-01", periods=n)
    for i in range(n_stocks):
        r = rng.normal(0.0005 + (calm_edge if i < 10 else 0), 0.008 if i < 10 else 0.03, n)
        c = 1000 * np.exp(np.cumsum(r))
        pd.DataFrame({"date": days, "open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e7}).to_parquet(folder / f"S{i}.parquet")
    return set(days)


def facts_of(folder, sessions):
    return pd.concat([older.daily_facts(p, sessions) for p in sorted(folder.glob("*.parquet"))], ignore_index=True)


def test_list_is_monthly_calm_rising_and_at_most_ten(tmp_path):
    lists = older.monthly_lists(facts_of(tmp_path, write(tmp_path)))
    picks = lists[lists["pick"]]
    assert set(picks["ticker"]) <= {f"S{i}" for i in range(10)}
    assert picks["above"].all() and picks.groupby("date").size().max() <= older.LIST_SIZE
    assert not lists["date"].dt.to_period("M").groupby(lists["date"]).first().duplicated().any()


def test_list_never_uses_later_prices(tmp_path):
    sessions = write(tmp_path)
    facts = facts_of(tmp_path, sessions)
    cut = sorted(sessions)[700]
    early = pd.concat([older.daily_facts(p, {d for d in sessions if d <= cut}) for p in sorted(tmp_path.glob("*.parquet"))])
    cols = ["date", "ticker", "liquid", "vol", "above"]
    pd.testing.assert_frame_equal(facts.loc[facts["date"] <= cut, cols].reset_index(drop=True), early[cols].reset_index(drop=True))


def test_equity_of_one_full_list_matches_its_trades(tmp_path):
    facts = facts_of(tmp_path, write(tmp_path))
    lists = older.monthly_lists(facts)
    first = lists[lists["pick"]].groupby("date").size().loc[lambda s: s > 0].index[0]
    one = lists[lists["date"] == first]
    curve = older.equity(one, facts)
    expected = (one.loc[one["pick"], "ret"] - older.COST).sum() / older.LIST_SIZE / older.SLEEVES
    assert (1 + curve).prod() - 1 == pytest.approx(expected, abs=0.003)
    assert (older.equity(one, facts, pd.Series({first: False})) == 0).all()


def test_judging_needs_every_check():
    rng = np.random.default_rng(1)
    days = pd.date_range("2010-01-31", "2021-09-30", freq="ME")

    def excess(mean):
        e = rng.normal(mean, 0.03, len(days))
        return pd.DataFrame({"net": e, "bench": 0.0, "excess": e}, index=days)
    good, bad = {"all": {"yearly": 0.20}}, {"all": {"yearly": 0.10}}
    index = {"all": {"yearly": 0.09}}
    assert older.judge_list(excess(0.02), good, index)["status"] == "proven"
    assert older.judge_list(excess(0.02), bad, index)["status"] == "unproven"     # less than the index with dividends
    assert older.judge_list(excess(-0.01), good, index)["status"] == "unproven"


def test_cash_rule_must_help_in_both_halves():
    a = {h: {"sharpe": 0.5, "worst_fall": -0.4} for h in ("2010-2015", "2016-2021")}
    b = {h: {"sharpe": 0.6, "worst_fall": -0.2} for h in a}
    assert older.judge_cash(a, b)["status"] == "useful"
    assert older.judge_cash(a, {**b, "2016-2021": {"sharpe": 0.4, "worst_fall": -0.2}})["status"] == "not useful"
