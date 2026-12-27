"""Remember what the site told people to buy, and follow each pick to its end."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from stock_scanner.backtest.engine import COST, PLAN_DAYS, follow_plan

COLUMNS = ["date", "ticker", "rule", "close", "buy_low", "buy_high", "target", "stop"]
PATH = Path("data/performance/picks.csv")
CLOSED = ("target", "stop", "time")


def load(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, parse_dates=["date"])


def record(path: Path, session: pd.Timestamp, picks: list[dict]) -> pd.DataFrame:
    """Save the list published for `session`. Publishing a session again replaces its list."""
    old = load(path)
    new = pd.DataFrame(
        [{"date": session, "ticker": p["ticker"], "rule": p["signal"], "close": p["close"], "buy_low": p["entry_low"],
          "buy_high": p["entry_high"], "target": p["tp_low"], "stop": p["cutloss"]} for p in picks], columns=COLUMNS)
    kept = old[old["date"] != session]
    out = pd.concat([d for d in (kept, new) if len(d)], ignore_index=True) if len(kept) or len(new) else new
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, date_format="%Y-%m-%d")
    return out


def follow(picks: pd.DataFrame, prices: dict[str, pd.DataFrame], session: pd.Timestamp) -> list[dict]:
    """Current state of every pick, newest first.

    A stock that is picked again while an earlier pick is still running is not counted twice.
    """
    out = []
    for ticker, rows in picks.sort_values("date").groupby("ticker"):
        df = prices.get(ticker)
        if df is None:
            continue
        pos = {d: i for i, d in enumerate(df["date"])}
        busy_until = None
        for p in rows.to_dict("records"):
            i = pos.get(p["date"])
            if i is None or (busy_until is not None and p["date"] < busy_until):
                continue
            # A later split rewrites the price history; move the published prices along with it.
            ratio = df["close"].iat[i] / p["close"]
            scale = ratio if abs(ratio - 1) > 0.005 else 1.0
            buy, stop, target = (p[k] * scale for k in ("buy_high", "stop", "target"))
            r = follow_plan(df, i, buy, stop, target)
            state = "missed" if r["state"] == "waiting" and p["date"] < session else r["state"]
            row = r.get("row", min(i + 1, len(df) - 1))
            if state in ("open", "waiting"):
                busy_until = session + pd.Timedelta(days=1)
            elif state in CLOSED:
                busy_until = df["date"].iat[row]
            out.append({
                "date": p["date"], "ticker": ticker, "rule": p["rule"], "state": state, "buy": buy, "stop": stop,
                "target": target, "entry": r.get("entry"), "close": df["close"].iat[-1], "days": row - i,
                "days_max": PLAN_DAYS, "ret": r["ret"] - COST if "ret" in r else None,
                "ended": df["date"].iat[row] if state in CLOSED or state == "missed" else None,
            })
    return sorted(out, key=lambda r: (r["date"], r["ticker"]), reverse=True)


def summary(followed: list[dict]) -> dict:
    done = [r["ret"] for r in followed if r["state"] in CLOSED]
    return {"closed": len(done), "missed": sum(r["state"] == "missed" for r in followed), "wins": sum(r > 0 for r in done), "avg_return": sum(done) / len(done) if done else None}
