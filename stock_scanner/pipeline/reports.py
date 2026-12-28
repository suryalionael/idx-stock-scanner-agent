"""Annual and quarterly report figures from Yahoo, for the monthly ranking.

    python -m stock_scanner.pipeline.reports --raw data/raw --store data/reports_yahoo

One JSON per stock, never published. Yahoo restates share counts for splits, but it does
not say when a report came out; stock_scanner/ranking.py decides when a figure may be used.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

FIELDS = {"net_income": "Net Income", "equity": "Stockholders Equity",
          "assets": "Total Assets", "shares": "Ordinary Shares Number"}


def table(*frames: pd.DataFrame) -> dict[str, dict[str, float]]:
    """{"2025-12-31": {"net_income": ...}}, leaving out what Yahoo does not have."""
    out: dict[str, dict[str, float]] = {}
    for name, row in FIELDS.items():
        for df in frames:
            if row in df.index:
                for day, value in df.loc[row].dropna().items():
                    out.setdefault(f"{day:%Y-%m-%d}", {})[name] = float(value)
    return out


def fetch(ticker: str) -> dict:
    import yfinance as yf

    t = yf.Ticker(ticker)
    annual = table(t.income_stmt, t.balance_sheet)
    quarterly = table(t.quarterly_income_stmt) if annual else {}
    return {"ticker": ticker, "fetched": f"{date.today()}",
            "currency": t.info.get("financialCurrency") if annual else None, "annual": annual, "quarterly": quarterly}


def download(tickers: list[str], store: Path, max_age: int = 0, workers: int = 4) -> tuple[int, list[str]]:
    """Fetch what is missing or older than `max_age` days. A failure keeps the old file."""
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    store.mkdir(parents=True, exist_ok=True)

    def one(ticker: str) -> str | None:
        path = store / f"{ticker}.json"
        if path.exists():
            age = (date.today() - date.fromisoformat(json.loads(path.read_text())["fetched"])).days
            if not max_age or age < max_age:
                return None
        for wait in (2, 15, 0):
            try:
                path.write_text(json.dumps(fetch(ticker)))
                return None
            except Exception:                  # yfinance raises many kinds, mostly rate limits
                time.sleep(wait)
        return ticker

    with ThreadPoolExecutor(workers) as pool:
        failed = [t for t in pool.map(one, tickers) if t]
    return len(tickers) - len(failed), failed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--store", type=Path, default=Path("data/reports_yahoo"))
    ap.add_argument("--max-age", type=int, default=0, help="refresh files older than this many days")
    a = ap.parse_args()
    ok, failed = download(sorted(p.stem for p in a.raw.glob("*.parquet") if not p.stem.startswith("^")), a.store, a.max_age)
    print(f"{ok} stocks ready, {len(failed)} failed: {failed[:10]}")


if __name__ == "__main__":
    main()
