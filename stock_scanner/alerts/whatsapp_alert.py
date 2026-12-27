"""Send the daily summary over WhatsApp (Meta Cloud API).

    python -m stock_scanner.alerts.whatsapp_alert            # send
    python -m stock_scanner.alerts.whatsapp_alert --dry-run  # only print it

WhatsApp only lets a business start a conversation with a pre-approved template,
so the text lives in Meta's template manager and we fill in five values:

    {{1}} session date   {{2}} the picks   {{3}} earlier picks that ended today
    {{4}} the caution line   {{5}} site link

Environment: WHATSAPP_TOKEN, WHATSAPP_PHONE_NUMBER_ID, WHATSAPP_TO (comma separated),
and optionally WHATSAPP_TEMPLATE, WHATSAPP_LANG, SITE_URL.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import requests
from loguru import logger

API = "https://graph.facebook.com/v23.0"
REQUIRED = ("WHATSAPP_TOKEN", "WHATSAPP_PHONE_NUMBER_ID", "WHATSAPP_TO")
MAX_PICKS = 5
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des")


def _one_line(text: str) -> str:
    """Meta rejects values with line breaks, tabs or long runs of spaces."""
    return re.sub(r"\s+", " ", text).strip()


def _number(v: float) -> str:
    return f"{v:,.0f}".replace(",", ".")


def _endings(today: dict) -> str:
    said = {"target": "kena target", "stop": "kena stop", "time": "habis waktu"}
    ended = [r for r in today["earlier"]["ended"] if r["ended"] == today["session"] and r["state"] in said]
    parts = [f"{r['ticker']} {said[r['state']]} ({r['ret'] * 100:+.1f}%)".replace(".", ",") for r in ended[:MAX_PICKS]]
    if len(ended) > MAX_PICKS:
        parts.append(f"dan {len(ended) - MAX_PICKS} lainnya")
    return "; ".join(parts) or "Tidak ada pilihan lama yang selesai hari ini"


def build_values(today: dict, site_url: str) -> list[str]:
    year, month, day = today["session"].split("-")
    picks = today["picks"]
    parts = [
        f"{p['ticker']} beli {'-'.join(dict.fromkeys(_number(p['levels'][k]) for k in ('entry_low', 'entry_high')))}, "
        f"target {_number(p['levels']['tp_low'])}, stop {_number(p['levels']['cutloss'])}"
        for p in picks[:MAX_PICKS]
    ]
    if len(picks) > MAX_PICKS:
        parts.append(f"dan {len(picks) - MAX_PICKS} lainnya")
    proven = any(r.get("status") == "proven" for r in today["backtest"]["rules"].values())
    caution = "Aturan yang terbukti ditandai di situs." if proven else "Belum ada aturan yang terbukti mengalahkan pasar."
    return [_one_line(v) for v in (
        f"{int(day)} {_MONTHS[int(month) - 1]} {year}",
        "; ".join(parts) or "Tidak ada saham yang lolos saringan",
        _endings(today),
        caution,
        site_url or "-",
    )]


def send(values: list[str], env: dict[str, str]) -> int:
    """Send to every recipient. Returns how many were accepted."""
    sent = 0
    for to in filter(None, (re.sub(r"\D", "", n) for n in env["WHATSAPP_TO"].split(","))):
        body = {
            "messaging_product": "whatsapp",
            "to": to,
            "type": "template",
            "template": {
                "name": env.get("WHATSAPP_TEMPLATE") or "idx_daily",
                "language": {"code": env.get("WHATSAPP_LANG") or "id"},
                "components": [{"type": "body", "parameters": [{"type": "text", "text": v} for v in values]}],
            },
        }
        try:
            r = requests.post(
                f"{API}/{env['WHATSAPP_PHONE_NUMBER_ID']}/messages",
                json=body, headers={"Authorization": f"Bearer {env['WHATSAPP_TOKEN']}"}, timeout=20,
            )
        except requests.RequestException as exc:
            logger.error(f"WhatsApp could not be reached: {type(exc).__name__}")
            continue
        if r.ok:
            sent += 1
        else:
            # Never log the recipient: workflow logs of a public repo are public.
            try:
                reason = r.json()["error"]["message"]
            except (ValueError, KeyError, TypeError):
                reason = "no reason given"
            logger.error(f"WhatsApp refused the message ({r.status_code}): {reason.replace(to, '***')}")
    return sent


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("site-data/today.json"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    env = dict(os.environ)
    values = build_values(json.loads(a.data.read_text(encoding="utf-8")), env.get("SITE_URL", ""))
    if a.dry_run:
        print("\n".join(f"{{{{{i}}}}} {v}" for i, v in enumerate(values, 1)))
        return 0
    missing = [k for k in REQUIRED if not env.get(k)]
    if missing:
        logger.info(f"WhatsApp is not set up ({', '.join(missing)} missing). Nothing sent.")
        return 0
    return 0 if send(values, env) else 1


if __name__ == "__main__":
    raise SystemExit(main())
