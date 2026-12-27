"""Backtest every rule and write data/published/backtest.json.

    python -m stock_scanner.backtest.run --raw data/raw
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd
from loguru import logger

from stock_scanner.backtest.engine import (
    COST,
    PLAN_DAYS,
    SWING_RULES,
    TRAIN_SHARE,
    add_forward_returns,
    evaluate_rules,
    plan_outcome,
    replay_signals,
)
from stock_scanner.pipeline.signal_engine import load_config

_CONFIG = Path("stock_scanner/configs/scanner_config.yaml")
_OUT = Path("data/published/backtest.json")
_MIN_STOCKS_TRADING = 0.25   # fewer than this share trading = the exchange was closed
_KEEP = ["date", "ticker", "signal", "scalping", "liquid", "ret_1", "ret_5", "ret_10", "ret_20"]


def market_sessions(raw_dir: Path) -> set[pd.Timestamp]:
    """Days the exchange was really open, judged by trading volume."""
    frames = [pd.read_parquet(p, columns=["date", "volume"]) for p in sorted(raw_dir.glob("*.parquet"))]
    allrows = pd.concat(frames)
    allrows["date"] = pd.to_datetime(allrows["date"])
    grouped = allrows.assign(traded=allrows["volume"] > 0).groupby("date")["traded"]
    return set(grouped.mean()[lambda s: s > _MIN_STOCKS_TRADING].index)


def replay_file(path: Path, config: dict, sessions: set) -> tuple[pd.DataFrame, list[dict]]:
    logger.remove()
    raw = pd.read_parquet(path)
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw[raw["date"].isin(sessions)]
    ticker = path.stem
    df = replay_signals(raw, ticker, config) if len(raw) else pd.DataFrame()
    if df.empty:
        return df, []
    df = add_forward_returns(df)
    df["ticker"] = ticker
    plans = []
    for i in df.index[df["signal"].isin(SWING_RULES) & df["liquid"]]:
        result = plan_outcome(df, i)
        if result:
            plans.append({"date": df["date"].iat[i], "rule": df["signal"].iat[i], "outcome": result[0], "ret": result[1]})
    return df.loc[df["liquid"], _KEEP], plans


def run(raw_dir: Path, config: dict, workers: int | None = None) -> dict:
    sessions = market_sessions(raw_dir)
    files = sorted(raw_dir.glob("*.parquet"))
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(partial(replay_file, config=config, sessions=sessions), files, chunksize=8))
    signals = pd.concat([p[0] for p in parts if len(p[0])], ignore_index=True)
    plans = pd.DataFrame([r for p in parts for r in p[1]], columns=["date", "rule", "outcome", "ret"])
    # Skip the warm-up year: long moving averages are not ready before it ends.
    dates = pd.DatetimeIndex(sorted(sessions))[200:]
    signals = signals[signals["date"] >= dates[0]]
    split = dates[int(len(dates) * TRAIN_SHARE)]
    return {
        "from": f"{dates[0]:%Y-%m-%d}",
        "split": f"{split:%Y-%m-%d}",
        "to": f"{dates[-1]:%Y-%m-%d}",
        "cost": COST,
        "plan_days": PLAN_DAYS,
        "stocks": int(signals["ticker"].nunique()),
        "rules": evaluate_rules(signals, plans, split),
    }


def _rounded(x):
    if isinstance(x, dict):
        return {k: _rounded(v) for k, v in x.items()}
    return round(x, 5) if isinstance(x, float) else x


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=_OUT)
    ap.add_argument("--workers", type=int)
    a = ap.parse_args()
    if not any(a.raw.glob("*.parquet")):
        sys.exit(f"No price files in {a.raw}")
    result = _rounded(run(a.raw, load_config(_CONFIG), a.workers))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    for rule, r in result["rules"].items():
        logger.info(f"{rule}: {r['status']} hold={r['hold_days']} train={r['train']} test={r['test']} plan={r['plan']}")


if __name__ == "__main__":
    main()
