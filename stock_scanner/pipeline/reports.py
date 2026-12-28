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
from datetime import date
from pathlib import Path

import pandas as pd

FIELDS = {"net_income": "Net Income", "equity": "Stockholders Equity",
          "assets": "Total Assets", "shares": "Ordinary Shares Number"}
KNOWN = "BBCA.JK"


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


def download(tickers: list[str], store: Path, max_age: int = 0, refresh: int | None = None, pause: float = 1.0,
             max_minutes: float = 20, get=fetch) -> list[str]:
    """Fetch what is missing or older than `max_age` days and return what is still to do.

    At most `refresh` old files are renewed per call, oldest first, to spread the load over days.

    When Yahoo has had enough it answers with empty tables instead of an error. So an empty
    answer counts only if a company that certainly has reports still gets one; otherwise stop.
    """
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    store.mkdir(parents=True, exist_ok=True)

    fetched = {t: json.loads((store / f"{t}.json").read_text())["fetched"] for t in tickers if (store / f"{t}.json").exists()}
    old = sorted((day, t) for t, day in fetched.items() if max_age and (date.today() - date.fromisoformat(day)).days >= max_age)
    todo = [t for t in tickers if t not in fetched] + [t for _, t in old[:refresh]]
    failed, stop_at = [], time.monotonic() + max_minutes * 60
    for i, ticker in enumerate(todo):
        if time.monotonic() > stop_at:
            return failed + todo[i:]
        try:
            report = get(ticker)
            if not report["annual"] and not get(KNOWN)["annual"]:
                return failed + todo[i:]
            if report["annual"] and not report["currency"]:
                raise ValueError("no currency")
            (store / f"{ticker}.json").write_text(json.dumps(report))
        except Exception:                      # yfinance raises many kinds
            failed.append(ticker)
        time.sleep(pause)
    return failed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--store", type=Path, default=Path("data/reports_yahoo"))
    ap.add_argument("--max-age", type=int, default=0, help="refresh files older than this many days")
    a = ap.parse_args()
    left = download(sorted(p.stem for p in a.raw.glob("*.parquet") if not p.stem.startswith("^")), a.store, a.max_age)
    print(f"{len(left)} stocks still to do: {left[:10]}")


if __name__ == "__main__":
    main()
