# Pemindai IDX

A rule-based scanner for the Indonesia Stock Exchange that is honest about whether its rules work. After each close it scans about 830 stocks, publishes a short list with entry, target and stop prices, and counts every past signal against the IHSG, losses included.

**No rule has beaten the market after costs so far.** The latest backtest is in [`data/published/backtest.json`](data/published/backtest.json) and on the site's Rekam jejak page. This is a research tool, not investment advice.

## How it works

```
GitHub Actions, 17:37 WIB (retry 05:17, 09:47)
  scan → archive and evaluate signals → site data → WhatsApp
                                          │
                                 site-data branch (one commit)
                                          │
                                 web/ on Vercel reads it
```

| Path | What it does |
|---|---|
| `stock_scanner/pipeline/run_daily_scan.py` | Downloads prices, applies the rules and filters, writes the scan |
| `stock_scanner/pipeline/performance.py` | Archives every signal and its next-day result |
| `stock_scanner/picks.py` | Remembers every published pick and follows it to its target, stop or time limit |
| `stock_scanner/backtest/` | Replays the same rules over five years of prices; `ideas.py` tests new ones ([results](docs/IDEAS.md)) |
| `stock_scanner/site_data.py` | Writes the JSON files the site reads |
| `stock_scanner/alerts/whatsapp_alert.py` | Sends the daily summary |
| `web/` | The site: Hari ini, Saham, Rekam jejak, Pergerakan |

Rule thresholds live in `stock_scanner/configs/scanner_config.yaml`. The design and its trade-offs are in [`docs/REWORK.md`](docs/REWORK.md).

## Run it locally

Needs Python 3.11+ and Node 22+. Copy `stock_scanner/configs/idx_universe.csv.example` to `idx_universe.csv` and fill in your stocks.

```bash
pip install -e ".[dev]"
python -m stock_scanner.pipeline.run_daily_scan
python -m stock_scanner.backtest.run
python -m stock_scanner.site_data --out web/public/data
npm --prefix web ci
npm --prefix web run dev
```

Tests: `pytest`, `ruff check .`, `npm --prefix web test`.

## Set up

**GitHub.** The secret `IDX_UNIVERSE_CSV` holds the stock list. Run the *Daily scan* workflow once by hand to create the `site-data` branch.

**Vercel.** Import the repository with `web` as the root directory. No environment variables are needed. Set `VITE_DATA_URL` only if the data lives somewhere else.

**WhatsApp** (optional; without it the job simply skips the message):

1. Create an app with WhatsApp at [developers.facebook.com](https://developers.facebook.com/documentation/business-messaging/whatsapp/get-started). The free test number can message up to five verified numbers.
2. Create a template named `idx_daily`, category Utility, language Indonesian:
   ```
   Hasil pemindaian IDX {{1}}: {{2}}. Pilihan sebelumnya: {{3}}. Catatan: {{4}} Selengkapnya: {{5}} (bukan nasihat investasi)
   ```
3. Create a permanent token with a [system user](https://developers.facebook.com/blog/post/2022/12/05/auth-tokens).
4. Add the secrets `WHATSAPP_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID` and `WHATSAPP_TO` (numbers like `62811…`, comma separated), and the variable `SITE_URL`.

Preview the message with `python -m stock_scanner.alerts.whatsapp_alert --data web/public/data/today.json --dry-run`.

## Every year

Add next year's exchange holidays to `stock_scanner/utils/trading_calendar.py` when IDX announces them.

## How a rule is judged

Buy at the next open, sell at the close after 1, 5, 10 or 20 sessions, pay 0.4% in costs, and compare with the average liquid stock over the same days. The holding period is chosen on the first 60% of the dates. The last 40% is used once, to judge.

| Verdict | Meaning |
|---|---|
| Terbukti | Beat the market in both periods, and the unseen one is unlikely to be luck (t ≥ 2) |
| Belum terbukti | Anything in between |
| Merugi | Lost to the market in both periods; left out of the daily list |

Known limits: stocks that have since been delisted are missing, which flatters results, and fundamental filters are not replayed.
