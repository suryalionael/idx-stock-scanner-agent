"""Test the monthly ranking once. The rule and the bar are in docs/IDEAS.md.

    python -m stock_scanner.pipeline.reports
    python -m stock_scanner.backtest.ranking
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from stock_scanner.backtest.engine import _MAX_OPEN_GAP, COST, t_stat
from stock_scanner.backtest.run import _rounded, market_sessions
from stock_scanner.ranking import LIST_SIZE, eligible, load_reports, month_ends, score

FROM = pd.Timestamp("2023-05-01")
MIN_T = 2.0


def panels(raw_dir: Path) -> dict[str, pd.DataFrame]:
    sessions = market_sessions(raw_dir)
    rows = pd.concat([pd.read_parquet(p, columns=["date", "open", "close", "volume"]).assign(ticker=p.stem)
                      for p in sorted(raw_dir.glob("*.parquet")) if not p.stem.startswith("^")])
    rows["date"] = pd.to_datetime(rows["date"])
    rows = rows[rows["date"].isin(sessions)].drop_duplicates(["date", "ticker"])
    return {k: rows.pivot(index="date", columns="ticker", values=k) for k in ("open", "close", "volume")}


def monthly_returns(p: dict[str, pd.DataFrame], ends: pd.DatetimeIndex) -> pd.DataFrame:
    """Buy at the open after each list, sell at the open after the next one. Dividends included."""
    close = p["close"].ffill()
    traded = p["volume"].fillna(0) > 0
    price = p["open"].where(traded & (p["open"] > 0))
    value = price.fillna(close)                                # suspended: still worth its last close
    jump = (close.pct_change(fill_method=None).abs() > _MAX_OPEN_GAP).cumsum()
    days = close.index
    after = [days[i + 1] for i in days.get_indexer(ends) if i + 1 < len(days)]
    out = {}
    for end, buy, sell in zip(ends, after, after[1:]):
        clean = jump.loc[sell] == jump.loc[end]
        out[end] = (value.loc[sell] / price.loc[buy] - 1).where(clean)
    return pd.DataFrame(out).T


def follow(lists: dict[pd.Timestamp, list[str]], returns: pd.DataFrame, pool: dict[pd.Timestamp, list[str]]) -> pd.DataFrame:
    """Per month: the list after costs on what was replaced, and the average eligible stock."""
    rows, held = [], set()
    for day in returns.index:
        r = returns.loc[day]
        got = r.reindex(lists[day]).dropna()
        new = 1 - len(held & set(got.index)) / max(len(got), 1)
        held = set(got.index)
        rows.append({"date": day, "net": got.mean() - COST * new, "bench": r.reindex(pool[day]).mean(),
                     "replaced": new, "stocks": len(got), "won": (got > 0).mean()})
    df = pd.DataFrame(rows).set_index("date")
    return df.assign(excess=df["net"] - df["bench"])


def stats(m: pd.DataFrame) -> dict:
    return {"months": len(m), "excess": float(m["excess"].mean()), "t": t_stat(m["excess"], 2),
            "beat": float((m["excess"] > 0).mean())}


def summary(m: pd.DataFrame) -> dict:
    half = m.index[len(m) // 2]
    return {**stats(m), "first_half": stats(m[m.index < half]), "second_half": stats(m[m.index >= half])}


def verdict(s: dict) -> str:
    ok = s["t"] >= MIN_T and min(s["first_half"]["excess"], s["second_half"]["excess"]) > 0
    return "proven" if ok else "unproven"


def yearly(monthly: pd.Series) -> float:
    return float((1 + monthly).prod() ** (12 / len(monthly)) - 1)


def run(p: dict, real_close: pd.DataFrame, rupiah: pd.Series, reports: pd.DataFrame) -> dict:
    days = p["close"].index
    real = real_close.reindex(days).ffill()
    ok = eligible(real, p["volume"].fillna(0))
    ends = month_ends(days)
    ends = ends[ends >= FROM]
    returns = monthly_returns(p, ends)
    day_move = p["close"].ffill().pct_change(fill_method=None)
    extra = {"calm": -day_move.rolling(60).std(),
             "momentum": (p["close"].ffill().shift(21) / p["close"].ffill().shift(252) - 1)}
    scored = {d: score(d, real.loc[d], ok.loc[d], reports, float(rupiah[:d].iloc[-1])) for d in returns.index}
    pool = {d: list(s.index) for d, s in scored.items()}

    def top(key) -> dict:
        return {d: list(key(d, s).sort_values(ascending=False).index[:LIST_SIZE]) for d, s in scored.items()}

    def mixed(d, s):
        more = [extra[k].loc[d].reindex(s.index).rank(pct=True).fillna(0.5) for k in extra]
        return s["value"] + s["quality"] + s["growth_rank"] + more[0] + more[1]

    main = follow(top(lambda d, s: s["score"]), returns, pool)
    main_summary = summary(main)
    out = {"status": verdict(main_summary), "from": f"{returns.index[0]:%Y-%m-%d}", "to": f"{returns.index[-1]:%Y-%m-%d}",
           "split": f"{main.index[len(main) // 2]:%Y-%m-%d}", "cost": COST, "min_t": MIN_T, "size": LIST_SIZE,
           "pool": float(pd.Series({d: len(x) for d, x in pool.items()}).mean()), **main_summary,
           "won": float(main["won"].mean()), "replaced": float(main["replaced"].iloc[1:].mean()),
           "yearly": yearly(main["net"]), "yearly_pool": yearly(main["bench"]),
           "worst_month": float(main["net"].min()),
           "parts": {"value": summary(follow(top(lambda d, s: s["value"]), returns, pool)),
                     "quality": summary(follow(top(lambda d, s: s["quality"]), returns, pool)),
                     "growth": summary(follow(top(lambda d, s: s["growth_rank"]), returns, pool))},
           "with_price_signals": summary(follow(top(mixed), returns, pool))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--store", type=Path, default=Path("data/reports_yahoo"))
    ap.add_argument("--out", type=Path, default=Path("data/published/ranking_test.json"))
    a = ap.parse_args()
    result = _rounded(run(panels(a.raw), pd.read_parquet(a.store / "close.parquet"),
                          pd.read_parquet(a.store / "fx.parquet")["rate"], load_reports(a.store)))
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
