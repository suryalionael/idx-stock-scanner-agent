"""Record every quarterly profit figure on the day Yahoo first shows it.

    python -m stock_scanner.earnings

Free sources do not say when a past quarter became public, so earnings surprises cannot be
tested on old data. This log can: a row marked `fresh` was not there on an earlier look, so
from `first_seen` on anyone could have acted on it. Yahoo also drops old quarters, and the one
from a year ago is what a surprise is measured against, so every quarter in sight is kept.
Rows are never changed. How the log will be judged is fixed in docs/IDEAS.md.
"""
from __future__ import annotations

import argparse
import logging
import random
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

PATH = Path("data/performance/earnings.csv")
COLUMNS = ["first_seen", "ticker", "quarter", "net_income", "revenue", "fresh"]
MIN_TURNOVER = 500_000_000
KNOWN = "BBCA.JK"              # certainly has reports
EMPTY_IN_A_ROW = 10            # then ask for KNOWN: Yahoo answers with empty tables when it has had enough
MIN_AGE_DAYS = 7               # nobody reports sooner than a week after the quarter


def load(path: Path = PATH) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path)


def fetch(ticker: str) -> pd.DataFrame:
    """Quarter, net income and revenue, in the currency the company reports in."""
    import yfinance as yf

    table = yf.Ticker(ticker).quarterly_income_stmt
    if "Net Income" not in table.index:
        return pd.DataFrame(columns=["quarter", "net_income", "revenue"])
    revenue = table.loc["Total Revenue"] if "Total Revenue" in table.index else pd.Series(index=table.columns, dtype=float)
    df = pd.DataFrame({"net_income": table.loc["Net Income"], "revenue": revenue}).astype(float).dropna(subset=["net_income"])
    return df.rename_axis("quarter").reset_index().assign(quarter=lambda d: pd.to_datetime(d["quarter"]).dt.strftime("%Y-%m-%d"))


def liquid(raw_dir: Path) -> list[str]:
    out = []
    for path in sorted(raw_dir.glob("*.parquet")):
        df = pd.read_parquet(path, columns=["date", "close", "volume"]).sort_values("date").tail(20)
        if not path.stem.startswith("^") and (df["close"] * df["volume"]).median() >= MIN_TURNOVER:
            out.append(path.stem)
    return out


def last_quarter(today: date) -> str:
    """The newest quarter that somebody may have reported by now."""
    return f"{pd.Timestamp(today - timedelta(days=MIN_AGE_DAYS)) + pd.offsets.Day(1) - pd.offsets.QuarterEnd(1):%Y-%m-%d}"


def new_rows(ticker: str, seen: pd.DataFrame, log: pd.DataFrame, today: date) -> pd.DataFrame:
    """Quarters not in the log yet. Only the newest can be fresh, and never on a first look."""
    known = log.loc[log["ticker"] == ticker, "quarter"]
    new = seen[~seen["quarter"].isin(known)].sort_values("quarter")
    fresh = (new["quarter"] == new["quarter"].max()) & (new["quarter"] > known.max()) if len(known) else False
    return new.assign(first_seen=f"{today}", ticker=ticker, fresh=fresh).astype({"fresh": int})[COLUMNS]


def record(tickers: list[str], path: Path = PATH, today: date | None = None, get=fetch, pause: float = 0.4,
           max_minutes: float = 15) -> dict:
    """Look at every stock whose latest quarter is still missing. Each answer is saved at once."""
    today = today or date.today()
    log = load(path)
    done = set(log.loc[log["quarter"] >= last_quarter(today), "ticker"])
    todo = [t for t in tickers if t not in done]
    random.Random(f"{today}").shuffle(todo)        # a run cut short should not always miss the same stocks
    result = {"to_check": len(todo), "checked": 0, "rows": 0, "fresh": 0, "stopped": ""}
    empty, stop_at = 0, time.monotonic() + max_minutes * 60
    path.parent.mkdir(parents=True, exist_ok=True)
    for ticker in todo:
        if time.monotonic() > stop_at:
            result["stopped"] = "out of time"
            break
        try:
            seen = get(ticker)
            empty = 0 if len(seen) else empty + 1
            if empty >= EMPTY_IN_A_ROW:
                if get(KNOWN).empty:
                    result["stopped"] = "Yahoo stopped answering"
                    break
                empty = 0
        except Exception as error:                 # yfinance raises many kinds
            logging.warning("%s: %s", ticker, error)
            continue
        rows = new_rows(ticker, seen, log, today)
        if len(rows):
            rows.to_csv(path, mode="a", header=not path.exists(), index=False)
        result["checked"] += 1
        result["rows"] += len(rows)
        result["fresh"] += int(rows["fresh"].sum())
        time.sleep(pause)
    return result


def surprises(log: pd.DataFrame) -> pd.DataFrame:
    """Profit against the same quarter a year earlier, as a share of that quarter's revenue."""
    before = log.assign(quarter=(pd.to_datetime(log["quarter"]) + pd.DateOffset(years=1)).dt.strftime("%Y-%m-%d"))
    df = log.merge(before[["ticker", "quarter", "net_income", "revenue"]], on=["ticker", "quarter"], suffixes=("", "_before"))
    df = df[df["revenue_before"] > 0]
    return df.assign(surprise=(df["net_income"] - df["net_income_before"]) / df["revenue_before"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--log", type=Path, default=PATH)
    ap.add_argument("--max-minutes", type=float, default=15)
    a = ap.parse_args()
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    print("Quarterly earnings:", record(liquid(a.raw), a.log, max_minutes=a.max_minutes))


if __name__ == "__main__":
    main()
