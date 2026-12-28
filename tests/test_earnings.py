from datetime import date

import pandas as pd
import pytest

from stock_scanner import earnings


def quarters(**profit):
    return pd.DataFrame([{"quarter": k[1:].replace("_", "-"), "net_income": float(v), "revenue": 100.0} for k, v in profit.items()],
                        columns=["quarter", "net_income", "revenue"])


OLD = dict(q2025_12_31=10, q2026_03_31=11, q2026_09_30=12)


def run(path, day, answers, tickers=("A.JK",)):
    asked = []

    def get(ticker):
        asked.append(ticker)
        return answers.get(ticker, quarters())
    return earnings.record(list(tickers), path, today=day, get=get, pause=0), asked


def test_only_a_report_that_appeared_since_the_last_look_is_fresh(tmp_path):
    path = tmp_path / "log.csv"
    r, _ = run(path, date(2026, 12, 28), {"A.JK": quarters(**OLD)})
    assert (r["rows"], r["fresh"]) == (3, 0)
    assert run(path, date(2027, 1, 5), {})[1] == []       # nothing can be due yet
    r, _ = run(path, date(2027, 1, 20), {"A.JK": quarters(**OLD)})
    assert (r["checked"], r["rows"]) == (1, 0)
    # the new quarter and an old one Yahoo filled in late; a restated figure is not touched
    later = {**OLD, "q2025_12_31": 99, "q2026_06_30": 5, "q2026_12_31": 30}
    r, _ = run(path, date(2027, 2, 1), {"A.JK": quarters(**later)})
    assert (r["rows"], r["fresh"]) == (2, 1)
    log = earnings.load(path)
    row = log[log["fresh"] == 1].iloc[0]
    assert (row["quarter"], row["first_seen"]) == ("2026-12-31", "2027-02-01")
    assert run(path, date(2027, 2, 2), {})[1] == []       # already has it
    s = earnings.surprises(log)
    assert s["surprise"].tolist() == [pytest.approx(0.2)]


def test_stops_when_yahoo_goes_quiet(tmp_path):
    names = [f"S{i}.JK" for i in range(40)]
    r, asked = run(tmp_path / "log.csv", date(2026, 12, 28), {}, names)
    assert r["stopped"] and len(asked) == earnings.EMPTY_IN_A_ROW + 1
    r, asked = run(tmp_path / "log.csv", date(2026, 12, 28), {earnings.KNOWN: quarters(**OLD)}, names)
    assert not r["stopped"] and r["checked"] == 40


@pytest.mark.parametrize("day, quarter", [
    (date(2026, 12, 28), "2026-09-30"), (date(2027, 1, 6), "2026-09-30"), (date(2027, 1, 7), "2026-12-31"),
    (date(2027, 4, 7), "2027-03-31")])
def test_last_quarter(day, quarter):
    assert earnings.last_quarter(day) == quarter
