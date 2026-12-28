"""One test on 2010-2021, years no rule here has seen. The plan is in docs/IDEAS.md.

    python -m stock_scanner.backtest.older --download   # prices only, into data/older
    python -m stock_scanner.backtest.older              # judge, once

CALM_LIST decides. Everything else is reported so the older years can also say something
about the rules already on the site.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from stock_scanner.backtest.engine import COST, add_forward_returns, summarize, t_stat
from stock_scanner.backtest.ideas import features
from stock_scanner.backtest.run import _CONFIG, _rounded, market_sessions
from stock_scanner.pipeline.fetch_yfinance import YFinanceFetcher, load_raw, save_raw
from stock_scanner.pipeline.signal_engine import load_config

DOWNLOAD_FROM = "2008-10-01"
FROM, HALF, TO = pd.Timestamp("2010-01-01"), pd.Timestamp("2016-01-01"), pd.Timestamp("2022-01-01")
HOLD = 60
LIST_SIZE = 10
SLEEVES = 3                 # a new list every month, each held about three months
CALM_SHARE = 0.2
MIN_TURNOVER = 500_000_000
MIN_MOVING_DAYS = 30        # of the last 60; a frozen price is not a calm one
MIN_T = 2.0
INDEX_DIVIDENDS = 0.02      # a year: stock prices here include dividends, the IHSG does not
INDEX = "^JKSE"
OLD_RULES = {"CALM_UPTREND": 60, "PRE_MARKUP": 20, "BREAKOUT": 20}


def download(tickers: list[str], store: Path) -> None:
    todo = [t for t in tickers if not (store / f"{t}.parquet").exists()]
    got = YFinanceFetcher(batch_size=60).fetch(todo, DOWNLOAD_FROM, f"{TO:%Y-%m-%d}")
    for ticker, df in got.items():
        save_raw(ticker, df, store)


# ---------------------------------------------------------------------------
# The monthly list
# ---------------------------------------------------------------------------

def daily_facts(path: Path, sessions: set) -> pd.DataFrame:
    """What the monthly list may use, known at each close, plus the trade that follows."""
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"].isin(sessions)]
    if len(df) < 200:
        return pd.DataFrame()
    df = add_forward_returns(df, (HOLD,))
    c = df["close"].astype(float)
    day = c.pct_change()
    return pd.DataFrame({
        "date": df["date"], "ticker": path.stem, "close": c, "entry": df["entry"], "ret": df[f"ret_{HOLD}"],
        "liquid": (c * df["volume"]).rolling(20).median() >= MIN_TURNOVER,
        "vol": day.rolling(60).std().where((day != 0).rolling(60).sum() >= MIN_MOVING_DAYS),
        "above": c > c.rolling(200).mean(),
    })


def monthly_lists(facts: pd.DataFrame) -> pd.DataFrame:
    """Every liquid stock on the last session of each month, with `pick` marked."""
    dates = pd.Series(sorted(facts["date"].unique()))
    ends = dates.groupby(dates.dt.to_period("M")).max()
    df = facts[facts["date"].isin(ends) & facts["liquid"] & (facts["date"] >= FROM)].copy()
    calm = df.groupby("date")["vol"].rank(pct=True) <= CALM_SHARE
    order = df["vol"].where(calm & df["above"]).groupby(df["date"]).rank(method="first")
    return df.assign(pick=order <= LIST_SIZE)


def list_excess(lists: pd.DataFrame) -> pd.DataFrame:
    """Per month: average pick after costs, and its lead over the average liquid stock."""
    done = lists.dropna(subset=["ret"])
    out = pd.DataFrame({"net": done[done["pick"]].groupby("date")["ret"].mean() - COST,
                        "bench": done.groupby("date")["ret"].mean()}).dropna()
    return out.assign(excess=out["net"] - out["bench"])


def equity(lists: pd.DataFrame, facts: pd.DataFrame, trade_on: pd.Series | None = None) -> pd.Series:
    """Daily returns of following every list. A third of the money per list, a tenth of
    that per stock; whatever is not invested sits in cash and earns nothing."""
    days = pd.DatetimeIndex(sorted(facts["date"].unique()))
    total, open_lists = np.zeros(len(days)), np.zeros(len(days))
    picks = lists[lists["pick"]].dropna(subset=["ret"])
    if trade_on is not None:
        picks = picks[picks["date"].map(trade_on).fillna(False).astype(bool)]
    by_stock = {t: g.set_index("date") for t, g in facts[facts["ticker"].isin(picks["ticker"])].groupby("ticker")}
    for date, group in picks.groupby("date"):
        i = days.get_loc(date)
        end = min(i + HOLD, len(days) - 1)
        open_lists[i + 1:end + 1] += 1
        for r in group.itertuples():
            path = by_stock[r.ticker]["close"]
            k = path.index.get_loc(date)
            path = path.iloc[k + 1:k + HOLD + 1]
            ret = path / path.shift(1).fillna(r.entry) - 1 - COST / HOLD
            total[days.get_indexer(path.index)] += ret.to_numpy() / LIST_SIZE
    live = days >= FROM
    return pd.Series(total / np.maximum(open_lists, SLEEVES), index=days)[live]


def describe(daily: pd.Series) -> dict:
    curve = (1 + daily).cumprod()
    sd = daily.std()
    return {"yearly": float(curve.iloc[-1] ** (245 / len(daily)) - 1),
            "worst_fall": float((curve / curve.cummax().clip(lower=1) - 1).min()),
            "sharpe": float(daily.mean() / sd * np.sqrt(245)) if sd > 0 else 0.0}


def in_parts(x, fn) -> dict:
    return {"all": fn(x), "2010-2015": fn(x[x.index < HALF]), "2016-2021": fn(x[x.index >= HALF])}


def judge_list(excess: pd.DataFrame, plain: dict, index: dict) -> dict:
    def part(e: pd.DataFrame) -> dict:
        return {"lists": len(e), "net": float(e["net"].mean()), "excess": float(e["excess"].mean()),
                "t": t_stat(e["excess"], SLEEVES - 1), "beat": float((e["excess"] > 0).mean())}
    r = in_parts(excess, part)
    checks = {"beats_average_in_both_halves": min(r["2010-2015"]["excess"], r["2016-2021"]["excess"]) > 0,
              "unlikely_luck": r["all"]["t"] >= MIN_T,
              "beats_index_with_dividends": plain["all"]["yearly"] > index["all"]["yearly"] + INDEX_DIVIDENDS}
    return {"status": "proven" if all(checks.values()) else "unproven", "checks": checks, **r}


def judge_cash(plain: dict, cash: dict) -> dict:
    """Useful only if it gives a smoother ride AND a smaller worst fall in both halves."""
    halves = ("2010-2015", "2016-2021")
    ok = all(cash[h]["sharpe"] > plain[h]["sharpe"] and cash[h]["worst_fall"] > plain[h]["worst_fall"] for h in halves)
    return {"status": "useful" if ok else "not useful"}


# ---------------------------------------------------------------------------
# The rules already on the site, exactly as they are
# ---------------------------------------------------------------------------

def _quiet_features(path: Path, config: dict, sessions: set) -> pd.DataFrame:
    logger.remove()
    return features(path, config, sessions)


def old_rules(df: pd.DataFrame) -> dict:
    df = df[(df["date"] >= FROM) & (df["date"] < TO)].copy()
    calm = df.groupby("date")["vol_60"].rank(pct=True) <= CALM_SHARE
    picked = {"CALM_UPTREND": calm & df["above_200"], "PRE_MARKUP": df["signal"] == "PRE_MARKUP",
              "BREAKOUT": df["signal"] == "BREAKOUT"}
    out = {}
    for rule, hold in OLD_RULES.items():
        t = df[["date"]].assign(ret=df[f"ret_{hold}"], bench=df.groupby("date")[f"ret_{hold}"].transform("mean"))[picked[rule]]
        out[rule] = {"hold_days": hold, "all": summarize(t, hold), "2010-2015": summarize(t[t["date"] < HALF], hold),
                     "2016-2021": summarize(t[t["date"] >= HALF], hold)}
    return out


def run(raw_dir: Path, index: pd.DataFrame, config: dict, workers: int | None = None) -> dict:
    files = [p for p in sorted(raw_dir.glob("*.parquet")) if p.stem != INDEX]
    sessions = {d for d in market_sessions(raw_dir) if d < TO}
    with ProcessPoolExecutor(workers) as pool:
        facts = pd.concat([f for f in pool.map(partial(daily_facts, sessions=sessions), files, chunksize=8) if len(f)],
                          ignore_index=True)
        signals = pd.concat([f for f in pool.map(partial(_quiet_features, config=config, sessions=sessions), files, chunksize=4)
                             if len(f)], ignore_index=True)
    lists = monthly_lists(facts)
    close = index.sort_values("date").set_index("date")["close"].astype(float)
    up = close > close.rolling(200).mean()
    plain, cash = equity(lists, facts), equity(lists, facts, up)
    idx = close.reindex(plain.index).ffill().pct_change().fillna(0.0)
    curves = {"list": in_parts(plain, describe), "list_with_cash_rule": in_parts(cash, describe), "ihsg": in_parts(idx, describe)}
    per_month = lists[lists["pick"]].groupby("date").size()
    return {"from": f"{FROM:%Y-%m-%d}", "to": f"{plain.index[-1]:%Y-%m-%d}", "cost": COST, "hold_days": HOLD, "min_t": MIN_T,
            "stocks": int(facts["ticker"].nunique()), "picks_per_list": float(per_month.mean()),
            "liquid_per_month": in_parts(lists.groupby("date").size(), lambda s: float(s.mean())),
            "calm_list": judge_list(list_excess(lists), curves["list"], curves["ihsg"]),
            "cash_rule": judge_cash(curves["list"], curves["list_with_cash_rule"]),
            "curves": curves, "rules": old_rules(signals)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"), help="only used for the list of stocks")
    ap.add_argument("--store", type=Path, default=Path("data/older"))
    ap.add_argument("--out", type=Path, default=Path("data/published/older.json"))
    ap.add_argument("--workers", type=int)
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    if a.download:
        download([INDEX, *sorted(p.stem for p in a.raw.glob("*.parquet"))], a.store)
        return
    result = _rounded(run(a.store, load_raw(INDEX, a.store), load_config(_CONFIG), a.workers))
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
