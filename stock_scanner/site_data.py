"""Write the small JSON files the website reads.

    python -m stock_scanner.site_data --out site-data

    today.json          market summary, rule verdicts, the short list and what became of earlier picks
    stocks.json         one line per stock, for search
    stock/BBCA.json     chart, levels, fundamentals and past signals
    track.json          every past signal against the IHSG, losses included
    movers.json         biggest moves of the last sessions
    monthly.json        the monthly list of 20 and how each list did
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from stock_scanner import monthly
from stock_scanner import picks as picks_log
from stock_scanner.backtest.engine import COST, HOLDS, add_forward_returns
from stock_scanner.pipeline.quality_filters import EXCLUDED_STATUSES
from stock_scanner.reference.issuers import get_company_name, get_sector
from stock_scanner.utils.trading_calendar import is_trading_day

CHART_SESSIONS = 250
MAX_PICKS = 10
MOVER_SESSIONS = 10
MOVERS_PER_SIDE = 15
MIN_TURNOVER = 500_000_000
CLOSED_PICKS_SHOWN = 20
LIST_RULES = ("PRE_MARKUP",)     # Breakout worked until 2021 but not since: docs/IDEAS.md
RULE_NAMES = ("BREAKOUT", "PRE_MARKUP", "SCALPING_HIGH")
_FUNDAMENTALS = ("pe_ratio", "pbv", "roe_pct", "der", "eps", "div_yield_pct", "revenue_growth_pct",
                 "profit_growth_pct", "public_float_pct")


def name_of(ticker: str, known: str | None = None) -> str:
    """Company name, or "" when we do not know it."""
    name = known or get_company_name(ticker)
    return "" if name == ticker else name


def code(ticker: str) -> str:
    return ticker.removesuffix(".JK")


# ---------------------------------------------------------------------------
# Today
# ---------------------------------------------------------------------------

def reasons(s: dict) -> list[str]:
    """Plain-language facts behind a signal, strongest first."""
    out = []
    close, ma20, ma50 = (s.get(k) or 0 for k in ("close", "ma20", "ma50"))
    if close > ma20 > ma50 > 0:
        out.append("Tren naik: harga di atas rata-rata 20 dan 50 hari")
    elif close > ma50 > 0:
        out.append("Harga di atas rata-rata 50 hari")
    vol = s.get("vol_ratio_20d") or 0
    if vol >= 1.5:
        out.append(f"Volume {vol:.1f}× rata-rata 20 hari".replace(".", ","))
    high = s.get("pct_from_52w_high")
    if high is not None and high >= -5:
        out.append("Dekat harga tertinggi 52 minggu")
    roc = s.get("roc20")
    if roc is not None and roc >= 5:
        out.append(f"Naik {roc:.0f}% dalam 20 hari")
    rsi = s.get("rsi14")
    if rsi is not None and rsi >= 70:
        out.append(f"Waspada: RSI {rsi:.0f}, sudah jenuh beli")
    return out


def short_list(stocks: list[dict], rules: dict) -> list[dict]:
    """Best swing setups. Rules that lost in the backtest are left out."""
    picks = [
        s for s in stocks
        if s["signal"] in LIST_RULES
        and rules.get(s["signal"], {}).get("status") != "losing"
        and s.get("final_status") not in EXCLUDED_STATUSES
        and s.get("trade_setup_status") == "active"
    ]
    picks.sort(key=lambda s: -(s.get("quality_adjusted_score") or 0))
    return picks[:MAX_PICKS]


def next_session(session: pd.Timestamp) -> str:
    d = session.date() + timedelta(days=1)
    while not is_trading_day(d):
        d += timedelta(days=1)
    return d.isoformat()


# ---------------------------------------------------------------------------
# Track record
# ---------------------------------------------------------------------------

def _mirror_index(df: pd.DataFrame, ihsg: pd.DataFrame) -> pd.DataFrame:
    """Add the index's open/close on each of the stock's own dates."""
    idx = ihsg.set_index("date")[["open", "close"]].rename(columns={"open": "i_open", "close": "i_close"})
    return df.join(idx, on="date")


def track_trades(archive: pd.DataFrame, prices: dict[str, pd.DataFrame], ihsg: pd.DataFrame):
    """Return (one row per past signal, daily returns while each trade was open)."""
    trades, daily = [], []
    for ticker, signals in archive.groupby("ticker"):
        df = prices.get(ticker)
        if df is None:
            continue
        df = _mirror_index(df, ihsg)
        pos = {d: i for i, d in enumerate(df["date"])}
        close, entry = df["close"].to_numpy(float), df["entry"].to_numpy(float)
        i_open, i_close = df["i_open"].to_numpy(float), df["i_close"].to_numpy(float)
        dates = df["date"].to_numpy()
        for date, rule in zip(signals["signal_date"], signals["signal"]):
            i = pos.get(date)
            if i is None:
                continue
            row = {"date": date, "ticker": ticker, "rule": rule}
            for h in HOLDS:
                r = df[f"ret_{h}"].iat[i]
                bench = i_close[i + h] / i_open[i + 1] - 1 if i + h < len(df) else np.nan
                ok = not (np.isnan(r) or np.isnan(bench))
                row[f"ret_{h}"] = r - COST if ok else np.nan
                row[f"ihsg_{h}"] = bench if ok else np.nan
                row[f"open_{h}"] = i + h >= len(df)
                if not ok:
                    continue
                for k in range(i + 1, i + h + 1):
                    first = k == i + 1
                    daily.append((rule, h, dates[k],
                                  close[k] / (entry[i] if first else close[k - 1]) - 1 - COST / h,
                                  i_close[k] / (i_open[k] if first else i_close[k - 1]) - 1))
            trades.append(row)
    return pd.DataFrame(trades), pd.DataFrame(daily, columns=["rule", "hold", "date", "ret", "ihsg"])


def track_summary(trades: pd.DataFrame, daily: pd.DataFrame) -> dict:
    out: dict = {}
    for rule in RULE_NAMES:
        t = trades[trades["rule"] == rule] if len(trades) else trades
        out[rule] = {}
        for h in HOLDS:
            done = t.dropna(subset=[f"ret_{h}"]) if len(t) else t
            stats = {"closed": len(done), "open": int(t[f"open_{h}"].sum()) if len(t) else 0}
            if len(done):
                r, b = done[f"ret_{h}"], done[f"ihsg_{h}"]
                curve = daily[(daily["rule"] == rule) & (daily["hold"] == h)].groupby("date")[["ret", "ihsg"]].mean()
                value = 100 * (1 + curve).cumprod()
                stats |= {
                    "win_rate": (r > 0).mean(), "avg_return": r.mean(), "avg_ihsg": b.mean(),
                    "best": r.max(), "worst": r.min(),
                    "curve": {"dates": [f"{d:%Y-%m-%d}" for d in value.index],
                              "signal": value["ret"].round(2).tolist(), "ihsg": value["ihsg"].round(2).tolist()},
                }
            out[rule][str(h)] = stats
    return out


# ---------------------------------------------------------------------------
# Movers
# ---------------------------------------------------------------------------

def movers(prices: dict[str, pd.DataFrame], session: pd.Timestamp, names: dict[str, str]) -> list[dict]:
    rows = []
    for ticker, df in prices.items():
        d = df.tail(MOVER_SESSIONS + 2)
        change = d["close"] / d["close"].shift(1) - 1
        after = change.shift(-1)
        real = (change != 0) & (change.abs() <= 0.36) & (d["close"] * d["volume"] >= MIN_TURNOVER)
        for i in d.index[real]:
            rows.append({"date": d["date"][i], "ticker": code(ticker), "name": names.get(ticker, ""),
                         "close": d["close"][i], "change": change[i], "after": after[i],
                         "turnover": d["close"][i] * d["volume"][i]})
    if not rows:
        return []
    df = pd.DataFrame(rows)
    df = df[df["date"] <= session]
    out = []
    for date in sorted(df["date"].unique(), reverse=True)[:MOVER_SESSIONS]:
        day = df[df["date"] == date].sort_values("change", ascending=False).drop(columns="date")
        out.append({"date": f"{pd.Timestamp(date):%Y-%m-%d}",
                    "up": day[day["change"] > 0].head(MOVERS_PER_SIDE).to_dict("records"),
                    "down": day[day["change"] < 0][::-1].head(MOVERS_PER_SIDE).to_dict("records")})
    return out


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def _clean(x):
    """JSON has no NaN; numbers are trimmed to what the site shows."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not math.isfinite(x) else round(float(x), 5)
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    return x


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(data), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def load_prices(raw_dir: Path, session: pd.Timestamp) -> dict[str, pd.DataFrame]:
    out = {}
    for p in sorted(raw_dir.glob("*.parquet")):
        df = pd.read_parquet(p)
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
        df = df[(df["date"] <= session) & (df["close"] > 0)]
        if len(df) > 1:
            out[p.stem] = add_forward_returns(df)
    return out


def _financials(path: Path) -> dict | None:
    """Yearly revenue and net profit, oldest first, in billions of rupiah."""
    try:
        annual = json.loads(path.read_text(encoding="utf-8")).get("annual", {})
    except (OSError, ValueError):
        return None
    pick = {k: sorted(annual.get(k) or [], key=lambda r: r["year"]) for k in ("revenue", "net_income")}
    return pick if any(pick.values()) else None


def _optional(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def export(base: Path, out: Path, raw_dir: Path | None = None) -> None:
    published = base / "data" / "published"
    scan = json.loads((published / "latest_scan.json").read_text(encoding="utf-8"))
    backtest = json.loads((published / "backtest.json").read_text(encoding="utf-8"))
    rules = backtest["rules"]
    session = pd.Timestamp(scan["scan_date"])
    prices = load_prices(raw_dir or base / "data" / "raw", session)
    ihsg = pd.read_parquet(published / "ihsg_recent.parquet")
    ihsg["date"] = pd.to_datetime(ihsg["date"])
    ihsg = ihsg[ihsg["date"] <= session].sort_values("date")
    archive = pd.read_csv(base / "data" / "performance" / "signals_archive.csv", parse_dates=["signal_date"])

    trades, daily = track_trades(archive, prices, ihsg)
    past = {t: g.sort_values("date", ascending=False) for t, g in trades.groupby("ticker")} if len(trades) else {}

    def past_of(ticker: str) -> list[dict]:
        g = past.get(ticker)
        if g is None:
            return []
        return [{"date": f"{r['date']:%Y-%m-%d}", "rule": r["rule"], **{f"r{h}": r[f"ret_{h}"] for h in HOLDS}}
                for r in g.head(30).to_dict("records")]

    stocks = []
    for s in scan["all_tickers"]:
        df = prices.get(s["ticker"])
        if df is None or not s.get("close"):
            continue
        close = df["close"].to_numpy(float)
        s |= {"change": close[-1] / close[-2] - 1, "name": name_of(s["ticker"], s.get("company_name")), "sector": get_sector(s["ticker"])}
        stocks.append(s)

    def level(s: dict) -> dict | None:
        if s.get("trade_setup_status") != "active":
            return None
        return {k: s[k] for k in ("cutloss", "entry_low", "entry_high", "tp_low", "tp_high")}

    def head(s: dict) -> dict:
        return {"ticker": code(s["ticker"]), "name": s["name"], "close": s["close"], "change": s["change"]}

    def tags(s: dict) -> list[str]:
        return [r for r in RULE_NAMES if r in (s["signal"], s.get("scalping_label"))]

    published_picks = short_list(stocks, rules)
    log = picks_log.record(base / picks_log.PATH, session, published_picks)
    followed = [{**r, "ticker": code(r["ticker"]), "date": f"{r['date']:%Y-%m-%d}",
                 "ended": r["ended"] and f"{r['ended']:%Y-%m-%d}"}
                for r in picks_log.follow(log, prices, session) if r["date"] < session]
    running = [r for r in followed if r["state"] == "open"]
    ended = sorted((r for r in followed if r["state"] in picks_log.CLOSED), key=lambda r: r["ended"], reverse=True)

    index_close = ihsg["close"].to_numpy(float)
    advancing = sum(s["change"] > 0 for s in stocks)
    declining = sum(s["change"] < 0 for s in stocks)
    _write(out / "today.json", {
        "session": scan["scan_date"],
        "next_session": next_session(session),
        "generated_at": scan["generated_at"],
        # The index can arrive later than the stocks; never show yesterday's as today's.
        "ihsg": None if ihsg["date"].iloc[-1] != session else {"close": index_close[-1], "change": index_close[-1] / index_close[-2] - 1},
        "breadth": {"up": advancing, "down": declining, "flat": len(stocks) - advancing - declining},
        "backtest": backtest,
        "picks": [{**head(s), "rule": s["signal"], "score": s["quality_adjusted_score"], "levels": level(s),
                   "reasons": reasons(s), "risks": s.get("risk_flags") or ""}
                  for s in published_picks],
        "earlier": {"running": running, "ended": ended[:CLOSED_PICKS_SHOWN], "summary": picks_log.summary(followed)},
    })
    _write(out / "stocks.json", [{**head(s), "tags": tags(s)} for s in stocks])
    for s in stocks:
        df = prices[s["ticker"]].tail(CHART_SESSIONS)
        _write(out / "stock" / f"{code(s['ticker'])}.json", {
            **head(s), "session": scan["scan_date"], "sector": s["sector"], "tags": tags(s),
            "levels": level(s), "reasons": reasons(s), "risks": s.get("risk_flags") or "",
            "rsi": s.get("rsi14"), "vol_ratio": s.get("vol_ratio_20d"), "from_high": s.get("pct_from_52w_high"),
            "ma20": s.get("ma20"), "ma50": s.get("ma50"),
            "fundamentals": {k: s.get(k) for k in _FUNDAMENTALS},
            "financials": _financials(published / "financials" / f"{code(s['ticker'])}.json"),
            "bars": [[f"{d:%Y-%m-%d}", *map(float, v)] for d, *v in
                     df[["date", "open", "high", "low", "close", "volume"]].itertuples(index=False)],
            "past": past_of(s["ticker"]),
        })
    _write(out / "track.json", {
        "from": f"{archive['signal_date'].min():%Y-%m-%d}", "to": scan["scan_date"], "cost": COST,
        "holds": list(HOLDS), "rules": track_summary(trades, daily), "ideas": _optional(published / "ideas.json"), "older": _optional(published / "older.json"),
        "flow": _optional(published / "flow.json"),
        "recent": [{"date": f"{r['date']:%Y-%m-%d}", "ticker": code(r["ticker"]), "rule": r["rule"],
                    **{f"r{h}": r[f"ret_{h}"] for h in HOLDS}, **{f"i{h}": r[f"ihsg_{h}"] for h in HOLDS}}
                   for r in (trades.sort_values("date", ascending=False).to_dict("records") if len(trades) else [])
                   if r["date"] >= session - timedelta(days=60)],
    })
    _write(out / "movers.json", {"session": scan["scan_date"], "min_turnover": MIN_TURNOVER,
                                  "days": movers(prices, session, {s["ticker"]: s["name"] for s in stocks})})
    _write(out / "monthly.json", monthly.site(base, raw_dir or base / "data" / "raw", session, {s["ticker"]: s["name"] for s in stocks}))
    logger.info(f"Site data for {scan['scan_date']}: {len(stocks)} stocks → {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("site-data"))
    a = ap.parse_args()
    export(a.base, a.out)


if __name__ == "__main__":
    main()
