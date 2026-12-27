import numpy as np
import pandas as pd
import pytest

from stock_scanner.alerts.level_calculator import compute_trading_levels
from stock_scanner.backtest import engine
from stock_scanner.backtest.run import run
from stock_scanner.pipeline.signal_engine import load_config

CONFIG = load_config("stock_scanner/configs/scanner_config.yaml")


def prices(closes, opens=None, **kw):
    c = np.asarray(closes, float)
    o = np.asarray(opens if opens is not None else closes, float)
    df = pd.DataFrame({"date": pd.bdate_range("2024-01-01", periods=len(c)), "ticker": "A", "open": o,
                       "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99, "close": c,
                       "volume": 1e7, "adj_close": c})
    return df.assign(**kw)


def noisy(n=400, seed=1):
    rng = np.random.default_rng(seed)
    c = 1000 * np.exp(np.cumsum(rng.normal(0.001, 0.02, n)))
    df = prices(c, c * (1 + rng.normal(0, 0.005, n)))
    df["volume"] = rng.integers(1e6, 2e7, n).astype(float)
    return df


@pytest.mark.parametrize("day", [250, 300, 349])
def test_signals_never_use_future_prices(day):
    raw = noisy()
    full = engine.replay_signals(raw, "A", CONFIG)
    known_then = engine.replay_signals(raw.iloc[: day + 1], "A", CONFIG)
    cols = ["total_score", "signal", "scalping"]
    pd.testing.assert_series_equal(full.loc[day, cols], known_then.loc[day, cols], check_exact=False)


def test_buys_next_open_and_sells_at_the_close():
    df = engine.add_forward_returns(prices([100, 110, 121, 130], opens=[100, 105, 115, 125]), holds=(1, 2))
    assert df["ret_1"][0] == pytest.approx(110 / 105 - 1)
    assert df["ret_2"][0] == pytest.approx(121 / 105 - 1)
    assert df["ret_1"].isna()[3]


def test_untrustworthy_or_impossible_trades_are_skipped():
    jump = engine.add_forward_returns(prices([100, 100, 500, 500, 500]), holds=(1,))   # unadjusted split
    assert jump["ret_1"].isna().tolist() == [False, True, False, False, True]
    locked = prices([100, 125, 126])
    locked.loc[1, ["open", "high", "low"]] = 125
    assert np.isnan(engine.add_forward_returns(locked, holds=(1,))["ret_1"][0])
    halted = prices([100, 100, 100], volume=[1e7, 0, 1e7])
    assert np.isnan(engine.add_forward_returns(halted, holds=(1,))["ret_1"][0])


def test_plan_assumes_the_stop_comes_first(monkeypatch):
    levels = {"cutloss": 95, "tp_low": 110, "entry_high": 100, "trade_setup_status": "active"}
    monkeypatch.setattr(engine, "compute_trading_levels", lambda row: levels)
    df = engine.add_forward_returns(prices([100] * 5), holds=(3,))
    df.loc[2, ["high", "low"]] = [112, 94]
    assert engine.plan_outcome(df, 0, days=3) == ("stop", pytest.approx(-0.05))
    df.loc[2, "low"] = 99
    assert engine.plan_outcome(df, 0, days=3) == ("target", pytest.approx(0.10))


def test_plan_is_a_limit_order_for_one_session():
    df = engine.add_forward_returns(prices([100, 104, 104, 112, 104], opens=[100, 104, 104, 104, 104]), holds=(1,))
    assert engine.follow_plan(df, 0, 100, 95, 110, 3)["state"] == "missed"      # never came down to 100
    r = engine.follow_plan(df, 0, 103.5, 95, 110, 3)                            # dipped to 102.96
    assert (r["state"], r["entry"], r["row"]) == ("target", 103.5, 3)
    assert engine.follow_plan(df, 0, 103.5, 95, 200, 10)["state"] == "open"
    assert engine.follow_plan(df, 4, 103.5, 95, 110, 3) == {"state": "waiting"}


@pytest.mark.parametrize("close", [120, 376, 565, 1695, 4210, 9875])
@pytest.mark.parametrize("signal", ["BREAKOUT", "PRE_MARKUP", "WATCH"])
@pytest.mark.parametrize("support", [0.93, 0.97, 0.995])
def test_every_price_in_the_buy_zone_meets_the_risk_reward_rule(close, signal, support):
    lv = compute_trading_levels(pd.Series({"close": close, "signal": signal, "atr_pct": 3, "ma20": close * support}))
    if lv["trade_setup_status"] == "active":
        assert lv["cutloss"] < lv["entry_low"] <= lv["entry_high"]
        assert (lv["tp_low"] - lv["entry_high"]) / (lv["entry_high"] - lv["cutloss"]) >= 1.5


def stats(excess, t=3.0, trades=500):
    return {"trades": trades, "excess": excess, "t": t}


@pytest.mark.parametrize("train, test, expected", [
    (stats(0.01), stats(0.01), "proven"),
    (stats(0.01), stats(0.01, t=1.5), "unproven"),
    (stats(0.01), stats(-0.01, t=-3), "unproven"),
    (stats(-0.01), stats(-0.01, t=-3), "losing"),
    (stats(0.01), stats(0.01, trades=20), "unproven"),
])
def test_verdict(train, test, expected):
    assert engine.verdict(train, test) == expected


def market(edge, n_days=300, n=30, seed=0):
    """Random stocks; the ones flagged BREAKOUT earn `edge` extra per trade."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.bdate_range("2024-01-01", periods=n_days):
        r = rng.normal(0, 0.02, n)
        r[:3] += edge
        rows.append(pd.DataFrame({"date": d, "ticker": range(n), "liquid": True, "scalping": "",
                                  "signal": ["BREAKOUT"] * 3 + ["NONE"] * (n - 3), **{f"ret_{h}": r for h in engine.HOLDS}}))
    return pd.concat(rows, ignore_index=True)


@pytest.mark.parametrize("edge, status", [(0.02, "proven"), (0.0, "losing")])
def test_real_edge_is_found_and_noise_is_not(edge, status):
    sig = market(edge)
    split = pd.Timestamp("2024-09-01")
    plans = pd.DataFrame(columns=["date", "rule", "outcome", "ret"])
    out = engine.evaluate_rules(sig, plans, split)
    assert out["BREAKOUT"]["status"] == status      # zero edge minus costs loses money
    assert out["PRE_MARKUP"]["status"] == "unproven"


def test_full_run_from_price_files(tmp_path):
    for i in range(4):
        noisy(700, seed=i).to_parquet(tmp_path / f"S{i}.JK.parquet")
    out = run(tmp_path, CONFIG, workers=1)
    assert out["from"] < out["split"] < out["to"]
    assert set(out["rules"]) == set(engine.RULES)
    assert sum(r["train"]["trades"] for r in out["rules"].values()) > 0
