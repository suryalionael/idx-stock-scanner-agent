"""Replay the live rules over price history and measure what following them returned.

How a trade is modelled
-----------------------
A signal appears after the close of day T. Buy at the open of T+1, sell at the close
of T+h. Costs are charged on the trade but not on the benchmark, which is the average
liquid stock over exactly the same window.
"""
from __future__ import annotations

from math import sqrt

import numpy as np
import pandas as pd

from stock_scanner.alerts.level_calculator import compute_trading_levels
from stock_scanner.pipeline.feature_builder import build_features
from stock_scanner.pipeline.performance import _MAX_OPEN_GAP
from stock_scanner.pipeline.scalping import compute_scalping_score
from stock_scanner.pipeline.signal_engine import compute_signal
from stock_scanner.pipeline.validator import validate

HOLDS = (1, 5, 10, 20)
COST = 0.004            # buy + sell fees and sales tax
TRAIN_SHARE = 0.6
MIN_TRADES = 100        # per period, before a rule can be judged
MIN_T = 2.0
PLAN_DAYS = 20          # how long a target/stop plan may stay open

SWING_RULES = ("BREAKOUT", "PRE_MARKUP", "WATCH")
SCALP_RULES = ("SCALPING_HIGH", "SCALPING_WATCH")
RULES = SWING_RULES + SCALP_RULES


# ---------------------------------------------------------------------------
# One stock
# ---------------------------------------------------------------------------

def replay_signals(raw: pd.DataFrame, ticker: str, config: dict) -> pd.DataFrame:
    """Signals for every day of one stock, using the same functions as the daily scan."""
    clean, _ = validate(raw, ticker, config.get("max_gap_fill_days", 2))
    if len(clean) < 60:
        return pd.DataFrame()
    df = compute_signal(build_features(clean), config)
    missing = [c for c in ("open", "high", "low") if c not in df.columns]
    df = df.merge(clean[["date", *missing]], on="date", how="left")
    min_turnover = config.get("liquidity", {}).get("min_turnover_idr", 500_000_000)
    df["liquid"] = df["close"] * df["volume"] >= min_turnover
    df["scalping"] = ""
    liquid = df["liquid"]
    if liquid.any():
        df.loc[liquid, "scalping"] = [
            compute_scalping_score(r)["scalping_label"] for r in df[liquid].to_dict("records")
        ]
    return df


def add_forward_returns(df: pd.DataFrame, holds: tuple[int, ...] = HOLDS) -> pd.DataFrame:
    """Add `ret_{h}`: buy next open, sell at the close `h` sessions after the signal.

    NaN means the trade could not have happened or its prices cannot be trusted.
    """
    df = df.sort_values("date").reset_index(drop=True)
    o, h, lo, c, v = (df[k].astype(float) for k in ("open", "high", "low", "close", "volume"))
    prev = c.shift(1)
    bad_day = (c / prev - 1).abs() > _MAX_OPEN_GAP
    bad_open = (o <= 0) | ((o / prev - 1).abs() > _MAX_OPEN_GAP) | (o > np.maximum(h, c) * 1.001)
    locked_up = (h == lo) & (o > prev)      # limit-up all day: nobody sells to you
    entry = o.where(~bad_open & ~locked_up & (v > 0)).shift(-1)
    bad_so_far = bad_day.cumsum()
    df["entry"] = entry
    for n in holds:
        clean = bad_so_far.shift(-n) == bad_so_far
        df[f"ret_{n}"] = (c.shift(-n) / entry - 1).where(clean)
    return df


def plan_outcome(df: pd.DataFrame, i: int, days: int = PLAN_DAYS) -> tuple[str, float] | None:
    """Follow the published entry/target/stop from row `i`. Returns (outcome, gross return).

    If a day touches both prices, the stop is assumed to come first.
    """
    entry = df["entry"].iat[i]
    if not entry > 0 or i + days >= len(df):
        return None
    if np.isnan(df[f"ret_{days}"].iat[i]):
        return None
    levels = compute_trading_levels(df.iloc[i])
    stop, target = levels["cutloss"], levels["tp_low"]
    if not 0 < stop < entry < target:
        return None
    window = slice(i + 1, i + 1 + days)
    for o, h, lo in zip(df["open"].iloc[window], df["high"].iloc[window], df["low"].iloc[window]):
        if lo <= stop:
            return "stop", min(o, stop) / entry - 1 if o > 0 else stop / entry - 1
        if h >= target:
            return "target", max(o, target) / entry - 1
    return "time", df["close"].iat[i + days] / entry - 1


# ---------------------------------------------------------------------------
# All stocks together
# ---------------------------------------------------------------------------

def t_stat(daily: pd.Series, lag: int) -> float:
    """Newey-West t-statistic: overlapping holding periods are not independent."""
    x = daily.dropna().to_numpy(float)
    n = len(x)
    if n < 10:
        return 0.0
    e = x - x.mean()
    var = e @ e / n
    for k in range(1, min(lag, n - 1) + 1):
        var += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / sqrt(var / n)) if var > 0 else 0.0


def summarize(trades: pd.DataFrame, hold: int) -> dict:
    """Stats for one rule in one period. Every signal day counts equally."""
    t = trades.dropna(subset=["ret", "bench"])
    if t.empty:
        return {"trades": 0, "days": 0}
    net = t["ret"] - COST
    daily = pd.DataFrame({"date": t["date"], "net": net, "excess": net - t["bench"]}).groupby("date").mean()
    return {
        "trades": int(len(t)),
        "days": int(len(daily)),
        "win_rate": float((net > 0).mean()),
        "avg_return": float(daily["net"].mean()),
        "excess": float(daily["excess"].mean()),
        "t": t_stat(daily["excess"], hold - 1),
    }


def verdict(train: dict, test: dict) -> str:
    """proven / unproven / losing, judged on both periods."""
    if min(train["trades"], test["trades"]) < MIN_TRADES:
        return "unproven"
    if train["excess"] > 0 and test["excess"] > 0 and test["t"] >= MIN_T:
        return "proven"
    if train["excess"] < 0 and test["excess"] < 0:
        return "losing"
    return "unproven"


def evaluate_rules(signals: pd.DataFrame, plans: pd.DataFrame, split: pd.Timestamp) -> dict:
    """Choose each rule's holding period on the first part, then judge it on the rest once."""
    out = {}
    long = signals.copy()
    for h in HOLDS:
        long[f"bench_{h}"] = long[f"ret_{h}"].where(long["liquid"]).groupby(long["date"]).transform("mean")
    dates = np.sort(long["date"].unique())
    # A training trade must also be closed before the split, or it leaks into the unseen part.
    before = dates[dates < np.datetime64(split)]
    for rule in RULES:
        col = "scalping" if rule in SCALP_RULES else "signal"
        picks = long[long[col] == rule]

        def part(h: int, unseen: bool, picks: pd.DataFrame = picks) -> dict:
            cutoff = split if unseen else pd.Timestamp(before[-h]) if len(before) >= h else split
            sel = picks[picks["date"] >= split] if unseen else picks[picks["date"] < cutoff]
            return summarize(sel[["date", f"ret_{h}", f"bench_{h}"]].set_axis(["date", "ret", "bench"], axis=1), h)

        train = {h: part(h, False) for h in HOLDS}
        usable = [h for h in HOLDS if train[h]["trades"]]
        if not usable:
            out[rule] = {"status": "unproven", "hold_days": None, "train": {"trades": 0}, "test": {"trades": 0}, "plan": None}
            continue
        hold = max(usable, key=lambda h: train[h]["excess"])
        test = part(hold, True)
        out[rule] = {
            "status": verdict(train[hold], test),
            "hold_days": hold,
            "train": train[hold],
            "test": test,
            "train_excess_by_hold": {str(h): train[h]["excess"] for h in usable},
            "plan": _plan_stats(plans[(plans["rule"] == rule) & (plans["date"] >= split)]),
        }
    return out


def _plan_stats(p: pd.DataFrame) -> dict | None:
    if p.empty:
        return None
    share = p["outcome"].value_counts(normalize=True)
    return {
        "trades": int(len(p)),
        "target_rate": float(share.get("target", 0)),
        "stop_rate": float(share.get("stop", 0)),
        "avg_return": float((p["ret"] - COST).groupby(p["date"]).mean().mean()),
    }

