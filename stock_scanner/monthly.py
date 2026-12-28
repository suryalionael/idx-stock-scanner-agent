"""The monthly list of 20: record it once, then follow it. The rule is frozen in docs/IDEAS.md.

    python -m stock_scanner.monthly        # in the daily job, after the scan

Most days this only refreshes a few company reports, so that everything is ready on the last
session of the month. The list is unproven, so it has no buy, stop or target price.
"""
from __future__ import annotations

import argparse
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from stock_scanner.backtest.engine import _MAX_OPEN_GAP
from stock_scanner.backtest.ranking import follow, monthly_returns, panels
from stock_scanner.pipeline import reports
from stock_scanner.ranking import (
    LIST_SIZE,
    MIN_TURNOVER,
    PARTS,
    add_price_signals,
    eligible,
    load_reports,
    price_signals,
    score,
)
from stock_scanner.utils.trading_calendar import last_trading_day

PATH = Path("data/performance/monthly.csv")
COLUMNS = ["list_date", "recorded", "rank", "ticker", "score", *PARTS, "close"]
FIRST = pd.Timestamp("2026-12-01")     # nothing before this is ever listed
MIN_REPORTS = 0.95                     # of the eligible stocks, before a list may be made
REFRESH_AFTER_DAYS = 20
REFRESH_A_DAY = 40


def load(path: Path = PATH) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, parse_dates=["list_date", "recorded"])


def last_session_of_month(day: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(last_trading_day((day + pd.offsets.MonthEnd(0)).date()))


def next_list(session: pd.Timestamp) -> pd.Timestamp:
    """The day the next list is made, seen from after the close of `session`."""
    end = last_session_of_month(session)
    return end if end > session else last_session_of_month(session + pd.offsets.MonthBegin(1))


def due(session: pd.Timestamp, log: pd.DataFrame) -> pd.Timestamp | None:
    """The month end whose list should exist by now but does not."""
    end = last_session_of_month(session)
    if end > session:
        end = last_session_of_month(session - pd.offsets.MonthBegin(1) - timedelta(days=1)
                                    if session.day > 1 else session - timedelta(days=1))
    return end if end >= FIRST and end not in set(log["list_date"]) else None


def candidates(p: dict[str, pd.DataFrame], day: pd.Timestamp) -> list[str]:
    """Everything that could be eligible on `day`. Stored prices are lowered for dividends, so the
    net is twice as wide as the rule; `eligible` decides on real prices."""
    turnover = (p["close"].ffill() * p["volume"].fillna(0)).loc[:day].tail(20).median()
    return list(turnover.index[turnover >= MIN_TURNOVER / 2])


def make(day: pd.Timestamp, session: pd.Timestamp, p: dict[str, pd.DataFrame], real_close: pd.DataFrame, rupiah: float,
         store: Path) -> pd.DataFrame | None:
    """Every eligible stock, best first; None while too many reports are missing."""
    real = real_close.reindex(p["close"].index).ffill().reindex(columns=p["close"].columns)
    ok = eligible(real, p["volume"].fillna(0)).loc[day]
    names = ok.index[ok]
    have = sum((store / f"{t}.json").exists() for t in names)
    if not len(names) or have < MIN_REPORTS * len(names):
        print(f"No list yet: reports for {have} of {len(names)} stocks")
        return None
    df = add_price_signals(score(day, real.loc[day], ok, load_reports(store), rupiah), day, price_signals(p["close"]))
    df = df.rename_axis("ticker").reset_index()
    return df.assign(list_date=day, recorded=session, rank=range(1, len(df) + 1),
                     close=real.loc[day].reindex(df["ticker"]).to_numpy())[COLUMNS]


def save(log: pd.DataFrame, new: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    both = pd.concat([log, new], ignore_index=True) if len(log) else new
    both.to_csv(path, index=False, date_format="%Y-%m-%d", float_format="%.7g")


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def results(log: pd.DataFrame, p: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.Series]:
    """Per list: after costs, next to the average eligible stock. The newest is still running.

    Also returns what each stock did since the newest list could be bought.
    """
    days = p["close"].index
    made = pd.DatetimeIndex(sorted(log["recorded"].unique()))
    made = made[made < days[-1]]                               # bought at the next open, so that must exist
    if not len(made):
        return pd.DataFrame(), pd.Series(dtype=float)
    finished = monthly_returns(p, made)
    close = p["close"].ffill()
    i = days.searchsorted(made[-1], side="right")
    bought = p["open"].iloc[i].where((p["volume"].iloc[i] > 0) & (p["open"].iloc[i] > 0))
    broken = (close.pct_change(fill_method=None).abs() > _MAX_OPEN_GAP).iloc[i:].any()
    since = (close.iloc[-1] / bought - 1).where(~broken)
    returns = pd.concat([finished, since.to_frame(made[-1]).T])
    by_list = {d: g.sort_values("rank") for d, g in log.groupby("recorded")}
    months = follow({d: list(by_list[d]["ticker"][:LIST_SIZE]) for d in made}, returns,
                    {d: list(by_list[d]["ticker"]) for d in made})
    return months.assign(list_date=[by_list[d]["list_date"].iloc[0] for d in months.index],
                         start=[days[days.searchsorted(d, side="right")] for d in months.index],
                         running=[d == made[-1] for d in months.index]), since


def site(base: Path, raw_dir: Path, session: pd.Timestamp, names: dict[str, str]) -> dict:
    """What the page shows."""
    test = base / "data" / "published" / "ranking_test.json"
    t = json.loads(test.read_text(encoding="utf-8")) if test.exists() else None
    out = {"session": f"{session:%Y-%m-%d}", "next": f"{next_list(session):%Y-%m-%d}", "size": LIST_SIZE, "list": None, "months": [],
           "test": t and {"from": t["from"], "to": t["to"], **{k: t["with_price_signals"][k] for k in ("months", "excess", "t")}}}
    log = load(base / PATH)
    log = log[log["recorded"] <= session]
    if log.empty:
        return out
    p = {k: v[v.index <= session] for k, v in panels(raw_dir).items()}
    months, since = results(log, p)
    lists = [g.sort_values("rank").head(LIST_SIZE) for _, g in log.groupby("list_date")]
    now, before = lists[-1], set(lists[-2]["ticker"]) if len(lists) > 1 else set()
    started = len(months) and months["list_date"].iloc[-1] == now["list_date"].iloc[0]
    close = p["close"].ffill().iloc[-1]
    out["list"] = {
        "date": f"{now['list_date'].iloc[0]:%Y-%m-%d}", "recorded": f"{now['recorded'].iloc[0]:%Y-%m-%d}", "started": bool(started),
        "of": int((log["list_date"] == now["list_date"].iloc[0]).sum()),
        "stocks": [{"ticker": r["ticker"].removesuffix(".JK"), "name": names.get(r["ticker"], ""),
                    "close": close.get(r["ticker"]), "since": since.get(r["ticker"]) if started else None,
                    "new": bool(before) and r["ticker"] not in before, **{k: r[k] for k in PARTS}} for r in now.to_dict("records")],
        "left": sorted(t.removesuffix(".JK") for t in before - set(now["ticker"]))}
    out["months"] = [{"date": f"{r['list_date']:%Y-%m-%d}", "start": f"{r['start']:%Y-%m-%d}", "net": r["net"], "average": r["bench"],
                      "excess": r["excess"], "running": bool(r["running"])} for r in months[::-1].to_dict("records")]
    return out


# ---------------------------------------------------------------------------
# Daily job
# ---------------------------------------------------------------------------

def download_closes(tickers: list[str], day: pd.Timestamp) -> tuple[pd.DataFrame, float]:
    """Real closing prices (not lowered for dividends) up to `day`, and rupiah per dollar."""
    import yfinance as yf

    start, end = f"{day - timedelta(days=150):%Y-%m-%d}", f"{day + timedelta(days=1):%Y-%m-%d}"
    parts = [yf.download(tickers[i:i + 100], start=start, end=end, auto_adjust=False, progress=False, threads=4)["Close"]
             for i in range(0, len(tickers), 100)]
    close = pd.concat(parts, axis=1)
    rate = yf.download("IDR=X", start=start, end=end, auto_adjust=False, progress=False)["Close"].iloc[:, 0].dropna()
    close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
    if close.empty or rate.empty or not np.isfinite(rate.iloc[-1]):
        raise RuntimeError("Yahoo returned no prices")
    if close.loc[close.index == day].notna().sum(axis=1).max() < MIN_REPORTS * len(tickers):
        raise RuntimeError(f"Closing prices for {day:%Y-%m-%d} are incomplete")
    return close, float(rate.iloc[-1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--store", type=Path, default=Path("data/reports_yahoo"))
    ap.add_argument("--scan", type=Path, default=Path("data/published/latest_scan.json"))
    ap.add_argument("--log", type=Path, default=PATH)
    a = ap.parse_args()
    session = pd.Timestamp(json.loads(a.scan.read_text(encoding="utf-8"))["scan_date"])
    p = panels(a.raw)
    tickers = candidates(p, session)
    left = reports.download(tickers, a.store, max_age=REFRESH_AFTER_DAYS, refresh=REFRESH_A_DAY)
    print(f"Company reports: {len(left)} of {len(tickers)} stocks still to do")
    log = load(a.log)
    day = due(session, log)
    if day is None:
        print(f"Next monthly list: {next_list(session):%Y-%m-%d}")
        return
    if day not in p["close"].index:
        raise SystemExit(f"No prices for {day:%Y-%m-%d}; no list made")
    p = {k: v[v.index <= day] for k, v in p.items()}
    close, rupiah = download_closes(candidates(p, day), day)
    new = make(day, session, p, close, rupiah, a.store)
    if new is not None:
        save(log, new, a.log)
        print(f"Monthly list for {day:%Y-%m-%d}: {', '.join(new['ticker'][:LIST_SIZE])}")


if __name__ == "__main__":
    main()
