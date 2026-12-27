# Rework: an honest IDX scanner

Status: approved 2026-12-27. Branch: `rework/honest-scanner`.

## Why

- The published picks (May–December 2026) did not beat the average liquid IDX stock, before or after costs.
- The morning scan ran late, so most alerts arrived after the 09:00 WIB open.
- ML, AI Lab and the Learning Agent added code but no output.
- The dashboard had 12 tabs and about 80 picks a day.

## Goals

1. Data is ready the evening before the next session, even if a scheduled job starts hours late.
2. Every rule is measured after costs against the market. A rule is "proven" only if it holds on data that was not used to choose anything.
3. A fast static site with four pages: Today, Stock, Track record, Movers.
4. Alerts go to WhatsApp. Telegram is gone.
5. Streamlit, ML ranking, AI Lab, the Learning Agent and all Claude/Anthropic code are gone.

Not goals: new trading rules, live prices, order placement, on-demand broker lookups (they need a server to protect the API key; the Python broker code stays for later).

This must never present an unproven rule as a recommendation.

## Approaches considered

| Site | Trade-off |
|---|---|
| **Static site, data fetched from a data branch (chosen)** | No server, no redeploy per scan, no daily data commits on `main` |
| Rebuild the site on every scan | Simple, but one deploy a day and data commits keep bloating the repo |
| Server-rendered app with an API | Allows live broker lookups, but adds hosting, secrets and upkeep |

| WhatsApp | Trade-off |
|---|---|
| **Meta Cloud API with an approved template (chosen)** | Official; needs a one-time Meta setup |
| Twilio | Official, but paid on top of Meta's fees |
| Unofficial gateways | Quick, but can get the number banned |

Instagram was dropped: its messaging API is built for replying to people who message you first.

## Design

**Pipeline.** One workflow, `daily.yml`: scan → evaluate past signals → movers → site data → WhatsApp. It runs at 17:37 WIB, with a 05:17 WIB retry. The target session is "the last session that has closed", not "today", so a run that starts after midnight still works. A run exits early if that session is already published, and fails if fewer than half the stocks have data for it yet.

**Prices.** Each update re-downloads the last few stored sessions. If the overlap disagrees with what is stored (split or dividend), the full history is downloaded again. An evaluation open more than 36% away from the previous close, or outside that day's range, is treated as missing: IDX price limits make it impossible.

**Backtest.** `stock_scanner/backtest/` replays the live rule code over about five years. Buy at the next open, sell at the close 1, 5, 10 or 20 sessions later, 0.4% round-trip cost. The benchmark is the average liquid stock over the same window. The holding period is chosen on the first 60% of dates; the last 40% is evaluated once. A rule is "proven" when its excess return after costs is positive in both parts and the unseen part has t ≥ 2. Results go to `data/published/backtest.json` every Friday, as part of the daily job.

Known limits: stocks delisted since are missing, which flatters results. Fundamental filters are not replayed, because their history is not available.

**Site.** Vite, React and TypeScript in `web/`, in Indonesian, hosted on Vercel. It reads small JSON files from the `site-data` branch, which always holds a single commit.

**Repo size.** Price bundles and generated reports are no longer committed to `main`. Only the permanent signal history is.

## Build order

1. Session target, fetch range, split repair, bad opens (`utils/trading_calendar.py`, `pipeline/fetch_yfinance.py`, `pipeline/performance.py`)
2. Remove Streamlit, AI Lab, Learning Agent, ML ranking, Claude and Telegram
3. Backtest engine and first results
4. Site data export, then the four pages
5. WhatsApp sender
6. Workflows, README, full verification

Each step ends with passing tests and its own commit.

## Cases that must not break

- The job starts after midnight, on a weekend, or twice for one session.
- The price source has not published today's session yet.
- A stock splits between two scans.
- No stock qualifies today, or every rule is unproven.
- WhatsApp is not configured, or rejects the message.
