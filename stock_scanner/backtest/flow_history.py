"""The foreign flow rule on free data from July 2019 to February 2025. Private test, run once.

    git clone --depth 1 --filter=blob:none --sparse \\
        https://github.com/wildangunawan/Dataset-Saham-IDX.git data/flow/dataset
    git -C data/flow/dataset sparse-checkout set Saham/Semua
    python -m stock_scanner.backtest.flow_history

The data belongs to PT Bursa Efek Indonesia and is for non-commercial use with the source named.
Only the summary leaves this machine. The rule and the bar are in docs/IDEAS.md.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from stock_scanner.backtest.engine import COST, add_forward_returns
from stock_scanner.backtest.flow import KEY, MIN_T, TOP_SHARE, UNIVERSE, WINDOW, judge
from stock_scanner.backtest.run import _rounded

DATASET = Path("data/flow/dataset/Saham/Semua")
COLUMNS = ["date", "previous", "high", "low", "close", "volume", "value", "foreign_sell", "foreign_buy"]
MIN_STOCKS = 100            # a date with fewer is a stray row, not a session


def read_stock(path: Path) -> pd.DataFrame:
    """20-session turnover and net foreign buying at each close, and the trade that follows.

    `previous` is the last close restated for splits, so close / previous is the true move.
    Opening prices are mostly missing, so a trade buys at the next session's average price.
    """
    df = pd.read_csv(path, usecols=COLUMNS)
    df["date"] = pd.to_datetime(df["date"].str[:10])
    df = df.sort_values("date").reset_index(drop=True)
    average = (df["value"] / df["volume"]).where(df["volume"] > 0)
    net = ((df["foreign_buy"] - df["foreign_sell"]) * average).fillna(0.0)
    adjusted = (df["close"] / df["previous"]).cumprod()
    scale = adjusted / df["close"]
    out = add_forward_returns(pd.DataFrame({
        "date": df["date"], "open": (average * scale).fillna(0.0), "high": df["high"] * scale,
        "low": df["low"] * scale, "close": adjusted, "volume": df["volume"]}), (WINDOW,))
    return pd.DataFrame({"ticker": path.stem, "date": df["date"], "turnover": df["value"].rolling(WINDOW).sum(),
                         "net": net.rolling(WINDOW).sum(), "ret": out[f"ret_{WINDOW}"]})


def dates_to_test(every: pd.DataFrame, offset: int = 0) -> pd.DataFrame:
    """The most traded stocks on every 20th session, judged only on what was known then."""
    count = every.groupby("date").size()
    sessions = pd.DatetimeIndex(sorted(count[count >= MIN_STOCKS].index))
    start_of = dict(zip(sessions[offset + WINDOW - 1::WINDOW], sessions[offset::WINDOW]))
    df = every[every["date"].isin(start_of)].dropna(subset=["turnover"])
    df = df[df.groupby("date")["turnover"].rank(ascending=False, method="first") <= UNIVERSE]
    return df.assign(start=df["date"].map(start_of), end=df["date"])


def verdict(df: pd.DataFrame, sign: int = 1) -> dict:
    return judge(df[[*KEY, "turnover", "ret"]], df[KEY].assign(net=df["net"] * sign))


def run(every: pd.DataFrame) -> dict:
    df = dates_to_test(every)
    used = df.dropna(subset=["ret"])
    ends = sorted(used["end"].unique())
    half = ends[len(ends) // 2]
    others = [verdict(dates_to_test(every, k))["excess"] for k in range(WINDOW)]
    return {"from": f"{ends[0]:%Y-%m-%d}", "to": f"{ends[-1]:%Y-%m-%d}", "split": f"{half:%Y-%m-%d}",
            "cost": COST, "hold_days": WINDOW, "universe": UNIVERSE, "top_share": TOP_SHARE, "min_t": MIN_T,
            **verdict(df), "first_half": verdict(df[df["end"] < half]), "second_half": verdict(df[df["end"] >= half]),
            "most_sold": verdict(df, -1),
            "start_days": {"mean": sum(others) / WINDOW, "positive": sum(x > 0 for x in others), "tried": WINDOW}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--out", type=Path, default=Path("data/published/flow.json"))
    ap.add_argument("--accessed", required=True, help="date the dataset was downloaded, for the credit line")
    a = ap.parse_args()
    with ProcessPoolExecutor(4) as pool:
        every = pd.concat(pool.map(read_stock, sorted(a.dataset.glob("*.csv")), chunksize=16), ignore_index=True)
    result = _rounded(run(every))
    result["source"] = {"owner": "PT Bursa Efek Indonesia", "name": "Dataset-Saham-IDX", "author": "wildangunawan",
                        "url": "https://github.com/wildangunawan/Dataset-Saham-IDX", "license": "CC BY-NC 4.0",
                        "accessed": a.accessed}
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
