"""One monthly score per stock from weak signals: cheap, profitable, growing, and optionally calm and rising.

The rule is fixed in docs/IDEAS.md. The backtest and the published list both use `score`,
so what is shown is exactly what was tested.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

LIST_SIZE = 20
MIN_TURNOVER = 500_000_000
MIN_MOVING_DAYS = 30               # of the last 60; a frozen price is not a price
WAIT = pd.DateOffset(months=4)     # annual reports are due after three; no publication dates here
STALE = pd.DateOffset(months=20)
PARTS = ("value", "quality", "growth_rank", "calm", "momentum")


def load_reports(store: Path) -> pd.DataFrame:
    """One row per stock and financial year, with last year's profit and the date it may be used."""
    rows = []
    for path in sorted(store.glob("*.json")):
        r = json.loads(path.read_text())
        if r["currency"] not in ("IDR", "USD"):
            continue
        rows += [{"ticker": r["ticker"], "usd": r["currency"] == "USD", "year_end": pd.Timestamp(day), **v}
                 for day, v in r["annual"].items()]
    df = pd.DataFrame(rows).dropna(subset=["net_income", "equity", "assets", "shares"], how="any")
    everything = pd.DataFrame(rows).set_index(["ticker", "year_end"])["net_income"]
    before = [everything.get((t, d - pd.DateOffset(years=1))) for t, d in zip(df["ticker"], df["year_end"])]
    df["growth"] = (df["net_income"] - pd.Series(before, index=df.index, dtype=float)) / df["assets"]
    df["usable"] = df["year_end"] + pd.offsets.Day(1) + WAIT
    return df[(df["equity"] > 0) & (df["assets"] > 0) & (df["shares"] > 0)].sort_values("usable")


def month_ends(sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The last session of every month that is over."""
    last = pd.Series(sessions, index=sessions).groupby(sessions.to_period("M")).max()
    return pd.DatetimeIndex(last.iloc[:-1])


def eligible(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """Traded enough, and really trading."""
    turnover = (close * volume).rolling(20).median()
    moving = (close.diff().fillna(0) != 0).rolling(60).sum()
    return (turnover >= MIN_TURNOVER) & (moving >= MIN_MOVING_DAYS)


def score(day: pd.Timestamp, price: pd.Series, ok: pd.Series, reports: pd.DataFrame, rupiah: float) -> pd.DataFrame:
    """Rank the eligible stocks on one day. `price` is the real close, not adjusted for dividends."""
    usable = reports[(reports["usable"] <= day) & (reports["year_end"] + STALE >= day)]
    df = usable.groupby("ticker").tail(1).set_index("ticker")
    df = df[df.index.isin(ok.index[ok.to_numpy(bool)])]
    worth = price.reindex(df.index) * df["shares"] / np.where(df["usd"], rupiah, 1.0)
    df = df.assign(worth=worth)[worth > 0]
    df["earnings_yield"] = df["net_income"] / df["worth"]
    df["book_yield"] = df["equity"] / df["worth"]
    df["roe"] = df["net_income"] / df["equity"]
    df["roa"] = df["net_income"] / df["assets"]
    rank = df[["earnings_yield", "book_yield", "roe", "roa", "growth"]].rank(pct=True)
    df["value"] = rank[["earnings_yield", "book_yield"]].mean(axis=1)
    df["quality"] = rank[["roe", "roa"]].mean(axis=1)
    df["growth_rank"] = rank["growth"].fillna(0.5)          # no earlier year: neither good nor bad
    df["score"] = (df["value"] + df["quality"] + df["growth_rank"]) / 3
    return df.sort_values(["score", "worth"], ascending=False)


def price_signals(close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """`close` includes dividends. Calm is low volatility; momentum leaves out the latest month."""
    close = close.ffill()
    return {"calm": -close.pct_change(fill_method=None).rolling(60).std(),
            "momentum": close.shift(21) / close.shift(252) - 1}


def add_price_signals(scored: pd.DataFrame, day: pd.Timestamp, signals: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The five-part score: `score` becomes the average of PARTS."""
    df = scored.assign(**{k: v.loc[day].reindex(scored.index).rank(pct=True).fillna(0.5) for k, v in signals.items()})
    df["score"] = df[list(PARTS)].mean(axis=1)
    return df.sort_values(["score", "worth"], ascending=False)
