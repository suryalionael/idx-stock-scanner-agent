"""Test a fixed list of new rules. The list is in docs/IDEAS.md and was written first.

    python -m stock_scanner.backtest.ideas --raw data/raw

Testing many ideas makes it likely that one looks good by luck, so the bar rises with
the number of ideas: MIN_T here is the one-sided 5% level divided by the six ideas.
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

from stock_scanner.backtest.engine import (
    COST,
    MIN_TRADES,
    TRAIN_SHARE,
    add_forward_returns,
    replay_signals,
    summarize,
)
from stock_scanner.backtest.run import _CONFIG, _rounded, market_sessions
from stock_scanner.pipeline.signal_engine import load_config

HOLDS = (5, 20, 60)
MIN_T = 2.39
IDEAS = ("MOMENTUM_12", "MOMENTUM_6", "MOMENTUM_12_UPTREND", "PRE_MARKUP_UPTREND", "DIP_IN_LEADER", "CALM_UPTREND")
_OUT = Path("data/published/ideas.json")


def features(path: Path, config: dict, sessions: set) -> pd.DataFrame:
    """Everything an idea may use, known at the close of each day."""
    logger.remove()
    raw = pd.read_parquet(path)
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw[raw["date"].isin(sessions)]
    df = replay_signals(raw, path.stem, config) if len(raw) else pd.DataFrame()
    if df.empty:
        return df
    df = add_forward_returns(df, HOLDS)
    c = df["close"].astype(float)
    day = c.pct_change()
    # A window that contains an unadjusted split says nothing about momentum.
    broken = (day.abs() > 0.36).astype(int)
    out = df[["date", "signal", "liquid", *[f"ret_{h}" for h in HOLDS]]].copy()
    out["ticker"] = path.stem
    out["mom_12"] = (c.shift(21) / c.shift(252) - 1).where(broken.rolling(252).sum() == 0)
    out["mom_6"] = (c.shift(21) / c.shift(126) - 1).where(broken.rolling(126).sum() == 0)
    out["ret_5d"] = c / c.shift(5) - 1
    out["vol_60"] = day.rolling(60).std()
    out["above_200"] = c > c.rolling(200).mean()
    return out[out["liquid"]]


def add_ideas(df: pd.DataFrame, index_up: pd.Series) -> pd.DataFrame:
    """One boolean column per idea. Ranks compare liquid stocks on the same day."""
    rank = {k: df.groupby("date")[k].rank(pct=True) for k in ("mom_12", "mom_6", "vol_60")}
    up = df["date"].map(index_up).fillna(False).astype(bool)
    return df.assign(
        MOMENTUM_12=rank["mom_12"] > 0.9,
        MOMENTUM_6=rank["mom_6"] > 0.9,
        MOMENTUM_12_UPTREND=(rank["mom_12"] > 0.9) & up,
        PRE_MARKUP_UPTREND=(df["signal"] == "PRE_MARKUP") & up,
        DIP_IN_LEADER=(rank["mom_12"] > 0.8) & df["above_200"] & (df["ret_5d"] <= -0.05),
        CALM_UPTREND=(rank["vol_60"] <= 0.2) & df["above_200"] & (df["ret_5d"].notna()),
    )


def judge(df: pd.DataFrame, split: pd.Timestamp) -> dict:
    """Holding period chosen on the older part, judged once on the newer part."""
    for h in HOLDS:
        df[f"bench_{h}"] = df.groupby("date")[f"ret_{h}"].transform("mean")
    dates = np.sort(df["date"].unique())
    before = dates[dates < np.datetime64(split)]
    out = {}
    for idea in IDEAS:
        picks = df[df[idea]]

        def part(h: int, unseen: bool, picks: pd.DataFrame = picks) -> dict:
            sel = picks[picks["date"] >= split] if unseen else picks[picks["date"] < pd.Timestamp(before[-h])]
            return summarize(sel[["date", f"ret_{h}", f"bench_{h}"]].set_axis(["date", "ret", "bench"], axis=1), h)

        older = {h: part(h, False) for h in HOLDS}
        usable = [h for h in HOLDS if older[h]["trades"] >= MIN_TRADES]
        if not usable:
            out[idea] = {"status": "unproven", "hold_days": None, "train": {"trades": 0}, "test": {"trades": 0}}
            continue
        hold = max(usable, key=lambda h: older[h]["t"])
        test = part(hold, True)
        works = older[hold]["excess"] > 0 and test["trades"] >= MIN_TRADES and test["excess"] > 0 and test["t"] >= MIN_T
        fails = older[hold]["excess"] < 0 and test["trades"] and test["excess"] < 0
        out[idea] = {"status": "proven" if works else "losing" if fails else "unproven",
                     "hold_days": hold, "train": older[hold], "test": test}
    return out


def run(raw_dir: Path, index: pd.DataFrame, config: dict, workers: int | None = None) -> dict:
    sessions = market_sessions(raw_dir)
    files = sorted(raw_dir.glob("*.parquet"))
    with ProcessPoolExecutor(workers) as pool:
        parts = [p for p in pool.map(partial(features, config=config, sessions=sessions), files, chunksize=8) if len(p)]
    dates = pd.DatetimeIndex(sorted(sessions))[252:]
    split = dates[int(len(dates) * TRAIN_SHARE)]
    close = index.sort_values("date").set_index("date")["close"]
    df = pd.concat(parts, ignore_index=True)
    df = add_ideas(df[df["date"] >= dates[0]].reset_index(drop=True), close > close.rolling(200).mean())
    return {"from": f"{dates[0]:%Y-%m-%d}", "split": f"{split:%Y-%m-%d}", "to": f"{dates[-1]:%Y-%m-%d}",
            "cost": COST, "min_t": MIN_T, "stocks": int(df["ticker"].nunique()), "ideas": judge(df, split)}


def download_index() -> pd.DataFrame:
    import yfinance as yf

    df = yf.Ticker("^JKSE").history(start="2020-06-01", auto_adjust=False).reset_index()
    return pd.DataFrame({"date": pd.to_datetime(df["Date"]).dt.tz_localize(None).dt.normalize(), "close": df["Close"]})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=_OUT)
    ap.add_argument("--workers", type=int)
    a = ap.parse_args()
    result = _rounded(run(a.raw, download_index(), load_config(_CONFIG), a.workers))
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    for idea, r in result["ideas"].items():
        print(f"{idea:20} {r['status']:9} hold={r['hold_days']} older={r['train']} newer={r['test']}")


if __name__ == "__main__":
    main()
