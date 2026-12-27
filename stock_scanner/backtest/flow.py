"""Does foreign buying predict returns? A cheap test before paying for daily data.

    python -m stock_scanner.backtest.flow --dry-run       # how many API requests it needs
    python -m stock_scanner.backtest.flow --max-requests 5000

Index Alpha returns one total per stock per date range, from 2025 on. So every 20 sessions
we ask for the last 20 sessions of the 200 most traded stocks, buy the top fifth by net
foreign buying as a share of turnover, and hold for 20 sessions. The rule is fixed in
docs/IDEAS.md. Downloads are kept in data/flow and never published or asked for twice.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
from loguru import logger

from stock_scanner.backtest.engine import COST, add_forward_returns, t_stat
from stock_scanner.backtest.run import _rounded, market_sessions

FIRST_DAY = pd.Timestamp("2025-01-01")     # the API refuses earlier dates
WINDOW = 20
UNIVERSE = 200
TOP_SHARE = 0.2
MIN_T = 2.0
MIN_PERIODS = 12
KEEP_IN_RESERVE = 1000                     # requests left for the owner's own use
STORE = Path("data/flow/foreign_20d.csv")
KEY = ["ticker", "start", "end"]


def build_universe(raw_dir: Path) -> pd.DataFrame:
    """The most traded stocks at each test date, judged only on what was known then."""
    sessions = pd.DatetimeIndex(sorted(market_sessions(raw_dir)))
    sessions = sessions[sessions >= FIRST_DAY]
    ends = sessions[WINDOW - 1::WINDOW]
    start_of = dict(zip(ends, sessions[::WINDOW]))
    rows = []
    for path in sorted(raw_dir.glob("*.parquet")):
        df = pd.read_parquet(path)
        df["date"] = pd.to_datetime(df["date"])
        df = add_forward_returns(df[df["date"].isin(sessions)], (WINDOW,))
        if len(df) < WINDOW:
            continue
        df["turnover"] = (df["close"] * df["volume"]).rolling(WINDOW).sum()
        rows.append(df.loc[df["date"].isin(ends), ["date", "turnover", f"ret_{WINDOW}"]].assign(ticker=path.stem))
    every = pd.concat(rows, ignore_index=True).dropna(subset=["turnover"])
    top = every[every.groupby("date")["turnover"].rank(ascending=False, method="first") <= UNIVERSE]
    return top.assign(start=top["date"].map(start_of), end=top["date"], ret=top[f"ret_{WINDOW}"])[[*KEY, "turnover", "ret"]]


def missing(universe: pd.DataFrame, have: pd.DataFrame) -> pd.DataFrame:
    if have.empty:
        return universe[KEY]
    m = universe[KEY].merge(have[KEY], on=KEY, how="left", indicator=True)
    return m[m["_merge"] == "left_only"][KEY]


def load(store: Path) -> pd.DataFrame:
    if not store.exists():
        return pd.DataFrame(columns=[*KEY, "net"])
    return pd.read_csv(store, parse_dates=["start", "end"])


def download(todo: pd.DataFrame, store: Path, limit: int, get, pause: float) -> int:
    """Ask for up to `limit` rows and save each answer at once, so a stop loses nothing."""
    store.parent.mkdir(parents=True, exist_ok=True)
    done = 0
    with store.open("a", encoding="utf-8") as f:
        if f.tell() == 0:
            f.write("ticker,start,end,net\n")
        for r in todo.head(limit).itertuples(index=False):
            start, end = f"{r.start:%Y-%m-%d}", f"{r.end:%Y-%m-%d}"
            data = get({"ticker": r.ticker.removesuffix(".JK"), "from": start, "to": end})
            f.write(f"{r.ticker},{start},{end},{float(data['net_foreign'])}\n")
            f.flush()
            done += 1
            time.sleep(pause)
    return done


def judge(universe: pd.DataFrame, flow: pd.DataFrame) -> dict:
    df = universe.merge(flow, on=KEY).dropna(subset=["ret", "net"])
    df = df[df["turnover"] > 0]
    df["share"] = df["net"] / df["turnover"]
    rank = df.groupby("end")["share"].rank(pct=True)
    bench = df.groupby("end")["ret"].mean()
    picks = df[rank > 1 - TOP_SHARE]
    excess = picks.groupby("end")["ret"].mean() - COST - bench
    t = t_stat(excess, 0)
    mean = float(excess.mean()) if len(excess) else 0.0
    proven = len(excess) >= MIN_PERIODS and mean > 0 and t >= MIN_T
    return {"status": "proven" if proven else "unproven", "periods": int(len(excess)), "trades": int(len(picks)),
            "excess": mean, "t": t, "win_rate": float((picks["ret"] > COST).mean()) if len(picks) else None,
            "beat_market": float((excess > 0).mean()) if len(excess) else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--store", type=Path, default=STORE)
    ap.add_argument("--out", type=Path, default=Path("data/flow/result.json"))
    ap.add_argument("--max-requests", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    universe = build_universe(a.raw)
    todo = missing(universe, load(a.store))
    print(f"{universe['end'].nunique()} test dates, {len(universe)} requests in all, {len(todo)} still to do")
    if a.dry_run:
        return
    if len(todo) and a.max_requests:
        from stock_scanner.pipeline.fetch_indexalpha import IndexAlphaFetcher, _get

        fetcher = IndexAlphaFetcher()
        usage = fetcher.check_usage()
        left = int(usage.get("remaining") or 0)
        limit = min(a.max_requests, left - KEEP_IN_RESERVE)
        if limit <= 0:
            sys.exit(f"The Index Alpha plan has {left} requests left. This test needs {len(todo)} "
                     f"and leaves {KEEP_IN_RESERVE} untouched. Nothing was downloaded.")
        logger.remove()
        n = download(todo, a.store, limit, lambda p: _get("/foreign-flow", p, fetcher._key())["data"], pause=0.55)
        print(f"Downloaded {n}")
    flow = load(a.store)
    if len(missing(universe, flow)):
        sys.exit("Not judged yet: the download is incomplete, and a partial answer would mislead.")
    result = _rounded(judge(universe, flow))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
