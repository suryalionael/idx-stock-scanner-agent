import json

import pytest
import requests

from stock_scanner.alerts import whatsapp_alert as wa

ENV = {"WHATSAPP_TOKEN": "t0ken", "WHATSAPP_PHONE_NUMBER_ID": "1", "WHATSAPP_TO": "+62 811-000, 62822000"}


def today(n=1, status="unproven"):
    pick = {"ticker": "BBCA", "levels": {"entry_low": 9000, "entry_high": 9100, "tp_low": 9500, "cutloss": 8800, "tp_high": 9900}}
    return {"session": "2026-12-23", "picks": [pick] * n, "earlier": {"ended": []}, "backtest": {"rules": {"BREAKOUT": {"status": status}}}}


class Reply:
    def __init__(self, status=200, body=None):
        self.status_code, self.ok, self._body = status, status < 400, body or {}

    def json(self):
        return self._body


def test_values():
    v = wa.build_values(today(7), "https://x.test")
    assert v[0] == "23 Des 2026"
    assert v[1].startswith("BBCA beli 9.000-9.100, target 9.500, stop 8.800; ") and v[1].endswith("dan 2 lainnya")
    assert "Belum ada aturan" in v[3]
    assert all("\n" not in x and "  " not in x and x for x in v)
    assert wa.build_values(today(0), "")[1] == "Tidak ada saham yang lolos saringan"


def test_says_which_earlier_picks_ended_today():
    row = {"ticker": "ACES", "state": "target", "ret": 0.0281, "ended": "2026-12-23"}
    old = {**row, "ended": "2026-12-22"}
    v = wa.build_values({**today(), "earlier": {"ended": [row, old, {**row, "ticker": "SMSM", "state": "missed"}]}}, "")
    assert v[2] == "ACES kena target (+2,8%)"
    assert "Tidak ada" in wa.build_values(today(), "")[2]


def test_sends_an_approved_template_to_each_number(monkeypatch):
    calls = []
    monkeypatch.setattr(wa.requests, "post", lambda url, **kw: calls.append(kw["json"]) or Reply())
    assert wa.send(["a", "b", "c", "d"], ENV) == 2
    assert [c["to"] for c in calls] == ["62811000", "62822000"]
    assert calls[0]["type"] == "template"


@pytest.mark.parametrize("failure", [
    Reply(400, {"error": {"message": "Bad number 62811000"}}), requests.ConnectionError("t0ken 62811000")])
def test_failures_never_leak_numbers_or_tokens(monkeypatch, failure):
    def post(*a, **k):
        if isinstance(failure, Exception):
            raise failure
        return failure
    logged = []
    monkeypatch.setattr(wa.requests, "post", post)
    monkeypatch.setattr(wa.logger, "error", logged.append)
    assert wa.send(["a"] * 4, {**ENV, "WHATSAPP_TO": "62811000"}) == 0
    assert logged and "62811000" not in logged[0] and "t0ken" not in logged[0]


def test_not_set_up_is_not_an_error(tmp_path, monkeypatch):
    for k in wa.REQUIRED:
        monkeypatch.delenv(k, raising=False)
    f = tmp_path / "today.json"
    f.write_text(json.dumps(today()))
    assert wa.main(["--data", str(f)]) == 0
