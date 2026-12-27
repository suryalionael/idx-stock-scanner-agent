from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf
from loguru import logger

from stock_scanner.pipeline.fetch_base import OHLCV_COLS, BaseFetcher
from stock_scanner.utils.trading_calendar import expected_market_date, now_wib

_DEFAULT_LOOKBACK_YEARS = 3
_DEFAULT_BATCH_SIZE = 20
_OVERLAP_SESSIONS = 5        # stored sessions re-downloaded to detect splits/dividends
_BASIS_TOLERANCE = 0.005     # relative close difference that means "prices were re-adjusted"


class YFinanceFetcher(BaseFetcher):
    """Fetcher berbasis yfinance dengan batch download dan single-ticker fallback."""

    def __init__(self, batch_size: int = _DEFAULT_BATCH_SIZE):
        self.batch_size = batch_size

    def fetch(self, tickers: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
        results = {}
        batches = [tickers[i:i + self.batch_size] for i in range(0, len(tickers), self.batch_size)]

        for batch in batches:
            logger.info(f"Downloading batch ({len(batch)} tickers): {batch[:5]}{'...' if len(batch) > 5 else ''}")
            try:
                raw = yf.download(
                    batch,
                    start=start,
                    end=end,
                    auto_adjust=True,
                    progress=False,
                    group_by="ticker",
                    threads=True,
                )
                for ticker in batch:
                    df = self._extract_ticker(raw, ticker, len(batch))
                    if df is not None and not df.empty:
                        results[ticker] = df
                    else:
                        logger.warning(f"{ticker}: no data returned from batch download")
            except Exception as e:
                logger.error(f"Batch download failed ({batch}): {e} — falling back to single fetch")
                for ticker in batch:
                    try:
                        df = self.fetch_single(ticker, start, end)
                        if not df.empty:
                            results[ticker] = df
                    except Exception as e2:
                        logger.error(f"{ticker}: single fetch fallback also failed — {e2}")

        return results

    def fetch_single(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
        if raw.empty:
            return pd.DataFrame()
        return self._normalize(raw, ticker)

    def _extract_ticker(self, raw: pd.DataFrame, ticker: str, n_tickers: int) -> pd.DataFrame | None:
        try:
            df = raw.copy() if n_tickers == 1 else raw[ticker].copy()
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if df.empty:
                return None
            return self._normalize(df, ticker)
        except KeyError:
            return None

    def _normalize(self, df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        df = df.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [c.lower() for c in df.columns]
        df.index.name = "date"
        df = df.reset_index()

        # Selalu Timestamp tz-naive normalized ke midnight
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
        df["ticker"] = ticker

        df = df.rename(columns={"adj close": "adj_close"})
        if "adj_close" not in df.columns:
            df["adj_close"] = df["close"]

        keep = [c for c in OHLCV_COLS if c in df.columns]
        return df[keep].dropna(subset=["close"])


def default_start_date(lookback_years: int = _DEFAULT_LOOKBACK_YEARS) -> str:
    return (datetime.today() - timedelta(days=365 * lookback_years)).strftime("%Y-%m-%d")


def default_end_date(now: datetime | None = None) -> str:
    """Exclusive end date that includes the last session that has closed.

    Before the close, today's bar is still moving, so it is left out.
    """
    session = expected_market_date(now or now_wib())
    return (session + timedelta(days=1)).strftime("%Y-%m-%d")


def save_raw(ticker: str, df: pd.DataFrame, raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{ticker}.parquet"
    df.to_parquet(path, index=False)
    logger.debug(f"{ticker}: saved {len(df)} rows → {path}")


def load_raw(ticker: str, raw_dir: Path) -> pd.DataFrame:
    path = raw_dir / f"{ticker}.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def _basis_changed(existing: pd.DataFrame, new: pd.DataFrame) -> bool:
    """True when the source now reports different closes for sessions we already store.

    Prices are split- and dividend-adjusted, so a corporate action rewrites history.
    Appending new bars to the old history would create a fake price jump.
    """
    both = existing[["date", "close"]].merge(new[["date", "close"]], on="date", suffixes=("_old", "_new"))
    both = both[both["close_old"] > 0]
    return bool(((both["close_new"] / both["close_old"] - 1).abs() > _BASIS_TOLERANCE).any())


def incremental_update(
    ticker: str,
    fetcher: BaseFetcher,
    raw_dir: Path,
    lookback_years: int = _DEFAULT_LOOKBACK_YEARS,
    end: str | None = None,
) -> pd.DataFrame:
    """Bring one ticker's stored history up to `end` (exclusive) and return it.

    New sessions are appended. If a split or dividend changed the stored prices,
    the whole history is downloaded again. An empty response keeps what we have.
    """
    end = end or default_end_date()
    existing = load_raw(ticker, raw_dir)

    if existing.empty:
        combined = fetcher.fetch_single(ticker, default_start_date(lookback_years), end)
        if not combined.empty:
            save_raw(ticker, combined, raw_dir)
        return combined

    existing["date"] = pd.to_datetime(existing["date"]).dt.tz_localize(None).dt.normalize()
    existing = existing.sort_values("date").reset_index(drop=True)
    last_date = existing["date"].iloc[-1]
    if last_date >= pd.Timestamp(end) - timedelta(days=1):
        return existing

    overlap_start = existing["date"].tail(_OVERLAP_SESSIONS).iloc[0].strftime("%Y-%m-%d")
    new_data = fetcher.fetch_single(ticker, overlap_start, end)
    if new_data.empty:
        logger.debug(f"{ticker}: no data {overlap_start} → {end}, keeping existing")
        return existing

    if _basis_changed(existing, new_data):
        start = existing["date"].iloc[0].strftime("%Y-%m-%d")
        rebuilt = fetcher.fetch_single(ticker, start, end)
        if rebuilt.empty:
            logger.warning(f"{ticker}: prices were re-adjusted but the full re-download failed")
            return existing
        logger.info(f"{ticker}: split/dividend detected, history rebuilt ({len(rebuilt)} rows)")
        save_raw(ticker, rebuilt, raw_dir)
        return rebuilt

    fresh = new_data[new_data["date"] > last_date]
    if fresh.empty:
        return existing
    combined = pd.concat([existing, fresh], ignore_index=True)
    save_raw(ticker, combined, raw_dir)
    return combined
