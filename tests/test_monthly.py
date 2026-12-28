import json

import numpy as np
import pandas as pd
import pytest

from stock_scanner import monthly
from stock_scanner.backtest.engine import COST


def ts(day):
    return pd.Timestamp(day)


@pytest.mark.parametrize("session, expected, upcoming", [
    ("2026-12-28", None, "2026-12-30"),              # November is before the first list
    ("2026-12-30", "2026-12-30", "2027-01-29"),      # 31 December is a holiday
    ("2027-01-04", "2026-12-30", "2027-01-29"),      # missed on the day: still made, recorded late
    ("2027-02-01", "2027-01-29", "2027-02-26"),      # also on the first day of a month
])
def test_when_a_list_is_due(session, expected, upcoming):
    log = monthly.load(monthly.Path("nowhere"))
    assert monthly.due(ts(session), log) == (expected and ts(expected))
    assert monthly.next_list(ts(session)) == ts(upcoming)


def test_a_list_is_made_only_once():
    log = pd.DataFrame({"list_date": [ts("2026-12-30")]})
    assert monthly.due(ts("2026-12-30"), log) is None
    assert monthly.due(ts("2027-01-04"), log) is None


def market(n=30, start="2025-10-01", end="2027-02-10"):
    days = pd.bdate_range(start, end)
    rng = np.random.default_rng(0)
    names = [f"S{i:02d}.JK" for i in range(n)]
    close = pd.DataFrame(1000 * np.exp(np.cumsum(rng.normal(0, 0.01, (len(days), n)), axis=0)), index=days, columns=names)
    return {"open": close.shift(1).fillna(1000.0), "close": close, "volume": close * 0 + 1e7}


def reports(store, names):
    for i, t in enumerate(names):
        year = {"net_income": 50.0 + 10 * i, "equity": 1000.0, "assets": 2000.0, "shares": 100.0}
        (store / f"{t}.json").write_text(json.dumps({"ticker": t, "currency": "IDR", "annual": {"2024-12-31": year, "2025-12-31": year}}))


def test_waits_for_reports_then_ranks_everything(tmp_path):
    p, day = market(), ts("2026-12-30")
    names = list(p["close"].columns)
    reports(tmp_path, names[:25])
    assert monthly.make(day, day, p, p["close"], 16000.0, tmp_path) is None
    reports(tmp_path, names)
    df = monthly.make(day, day, p, p["close"], 16000.0, tmp_path)
    assert list(df.columns) == monthly.COLUMNS and len(df) == 30
    assert df["score"].is_monotonic_decreasing
    assert np.allclose(df["score"], df[list(monthly.PARTS)].mean(axis=1))


def lists(*made):
    """[(list_date, recorded, tickers best first)]"""
    return pd.DataFrame([{"list_date": ts(d), "recorded": ts(r), "rank": k + 1, "ticker": t, "close": 1.0,
                          **{x: 0.5 for x in ("score", *monthly.PARTS)}} for d, r, names in made for k, t in enumerate(names)])


def test_results_start_after_the_list_was_recorded():
    p = market()
    names = list(p["close"].columns)
    log = lists(("2026-12-30", "2027-01-04", names), ("2027-01-29", "2027-01-29", names[5:] + names[:5]))
    m, since = monthly.results(log, p)
    o, c = p["open"], p["close"]
    january = o.loc["2027-02-01"] / o.loc["2027-01-05"] - 1
    assert m["net"].iloc[0] == pytest.approx(january[names[:20]].mean() - COST)
    assert m["bench"].iloc[0] == pytest.approx(january.mean())
    running = c.iloc[-1] / o.loc["2027-02-01"] - 1
    assert m["net"].iloc[1] == pytest.approx(running[names[5:25]].mean() - COST * 5 / 20)
    assert m["running"].tolist() == [False, True]
    assert since[names[7]] == pytest.approx(running[names[7]])
    # on the evening a list is made nobody can have bought it yet
    today = {k: v[:"2026-12-30"] for k, v in p.items()}
    assert monthly.results(lists(("2026-12-30", "2026-12-30", names)), today)[0].empty


def test_site_before_and_after_the_first_list(tmp_path):
    raw, perf = tmp_path / "data/raw", tmp_path / "data/performance"
    raw.mkdir(parents=True), perf.mkdir(parents=True)
    out = monthly.site(tmp_path, raw, ts("2026-12-28"), {})
    assert (out["list"], out["next"], out["months"]) == (None, "2026-12-30", [])
    p = market()
    for t in p["close"]:
        pd.DataFrame({k: v[t] for k, v in p.items()}).rename_axis("date").reset_index().to_parquet(raw / f"{t}.parquet")
    names = list(p["close"].columns)
    log = lists(("2026-12-30", "2026-12-30", names), ("2027-01-29", "2027-01-29", names[5:] + names[:5]))
    monthly.save(monthly.load(tmp_path / "none"), log, tmp_path / monthly.PATH)
    evening = monthly.site(tmp_path, raw, ts("2027-01-29"), {"S05.JK": "Lima"})
    assert evening["list"]["started"] is False and evening["list"]["stocks"][0]["since"] is None
    assert evening["list"]["stocks"][0]["name"] == "Lima" and evening["list"]["of"] == 30
    assert evening["list"]["left"] == ["S00", "S01", "S02", "S03", "S04"]
    assert [m["running"] for m in evening["months"]] == [True]
    later = monthly.site(tmp_path, raw, ts("2027-02-10"), {})
    assert [m["date"] for m in later["months"]] == ["2027-01-29", "2026-12-30"]
    assert sum(s["new"] for s in later["list"]["stocks"]) == 5
    assert later["list"]["stocks"][0]["since"] is not None


def test_candidates_cover_everything_the_rule_may_pick():
    p = market(n=4)
    day = p["close"].index[-1]
    p["volume"].iloc[:, 0] = 400_000.0                     # about Rp400 million a day: too close to call from here
    p["volume"].iloc[:, 1] = 100_000.0
    assert monthly.candidates(p, day) == ["S00.JK", "S02.JK", "S03.JK"]
