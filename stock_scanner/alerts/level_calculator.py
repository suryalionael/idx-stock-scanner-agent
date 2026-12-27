"""Trading level calculator for IDX stocks.

Computes entry zone, take-profit targets, and cutloss levels
from technical indicators already present in the signals DataFrame.

IDX Tick Size Reference (BEI regulations):
    Price < 200        → tick = 1
    200  ≤ price < 500 → tick = 2
    500  ≤ price < 2000 → tick = 5
    2000 ≤ price < 5000 → tick = 10
    price ≥ 5000       → tick = 25

Level logic per signal type:
    BREAKOUT   : entry at current close to close + 0.5 ATR
    PRE_MARKUP : entry at support zone (MA20 area) up to current price
    WATCH      : entry on pullback below current price (narrower range)
    AVOID/NONE : trade_setup_status = "inactive", all price fields = 0

Risk-reward: entry_high is the most you may pay. It is lowered until the target is
still worth min_rr times the loss at the stop, so the ratio holds anywhere in the zone.

trade_setup_status:
    "active"   — BREAKOUT, PRE_MARKUP, WATCH
    "low_rr"   — no price in the entry zone reaches min_rr
    "inactive" — AVOID, NONE, missing close
"""
from __future__ import annotations

import pandas as pd

# ---------------------------------------------------------------------------
# IDX Tick helpers
# ---------------------------------------------------------------------------

def get_tick_size(price: float) -> int:
    """Return IDX lot tick size for the given price."""
    if price < 200:
        return 1
    if price < 500:
        return 2
    if price < 2_000:
        return 5
    if price < 5_000:
        return 10
    return 25


def round_to_tick(price: float, tick: int, down: bool = False) -> int:
    """Round price to nearest tick. If down=True, round toward lower price."""
    if tick <= 0:
        return int(price)
    if down:
        return int(price // tick * tick)
    return int((price + tick / 2) // tick * tick)


# ---------------------------------------------------------------------------
# Internal constants
# ---------------------------------------------------------------------------

MIN_RR = 1.5

_ACTIVE_SIGNALS  = {"BREAKOUT", "PRE_MARKUP", "WATCH"}

_INACTIVE_RESULT = {
    "entry_low":          0,
    "entry_high":         0,
    "tp_low":             0,
    "tp_high":            0,
    "cutloss":            0,
    "trade_setup_status": "inactive",
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_trading_levels(row: pd.Series, min_rr: float = MIN_RR) -> dict:
    """Compute entry/TP/cutloss from a signal row.

    Returns:
        {
            "entry_low":           int,
            "entry_high":          int,
            "tp_low":              int,
            "tp_high":             int,
            "cutloss":             int,
            "trade_setup_status":  "active" | "low_rr" | "inactive",
        }

    trade_setup_status:
        "active"   — BREAKOUT, PRE_MARKUP, WATCH (levels are meaningful)
        "inactive" — AVOID, NONE, or missing close (all price fields = 0)
    """
    close  = _safe_float(row.get("close"))
    signal = str(row.get("signal", "")).upper()

    # Bail early for inactive signals or missing price
    if not close or close <= 0 or signal not in _ACTIVE_SIGNALS:
        return dict(_INACTIVE_RESULT)

    tick = get_tick_size(close)

    # ATR: prefer atr14, fallback to atr_pct * close / 100, then 2.5%
    atr = _safe_float(row.get("atr14")) or 0.0
    if atr <= 0:
        atr_pct = _safe_float(row.get("atr_pct")) or 0.0
        atr = close * atr_pct / 100 if atr_pct > 0 else close * 0.025

    # Support references
    ma20 = _safe_float(row.get("ma20")) or 0.0
    ma50 = _safe_float(row.get("ma50")) or 0.0

    # Nearest support below close
    candidates = [s for s in [ma20, ma50] if 0 < s < close]
    support = max(candidates) if candidates else close * 0.95

    # ── Entry zone ────────────────────────────────────────────────────────
    if signal == "BREAKOUT":
        # Stock already breaking out — buy at current or slight chase
        entry_low  = close
        entry_high = close + atr * 0.5

    elif signal == "PRE_MARKUP":
        # Building up — entry from near support to current price
        # Cap entry_low at close so we never have entry_low > entry_high
        entry_low  = min(max(support * 1.005, close * 0.97), close)
        entry_high = close

    else:  # WATCH — wait for pullback, tighter range
        entry_high = close * 0.99
        entry_low  = min(max(support, close * 0.95), entry_high)

    # ── Cutloss ───────────────────────────────────────────────────────────
    # Below support by ~0.5 ATR, hard floor at -8% from close
    cutloss_raw = support - atr * 0.5
    cutloss_raw = max(cutloss_raw, close * 0.92)

    # ── TP: risk-reward ratio ─────────────────────────────────────────────
    risk = entry_low - cutloss_raw
    if risk <= 0:
        risk = close * 0.03  # fallback 3% risk
    tp_low_raw  = entry_high + risk * 1.8
    tp_high_raw = entry_high + risk * 3.0

    # ── Round everything to tick ──────────────────────────────────────────
    low, high = round_to_tick(entry_low, tick), round_to_tick(entry_high, tick)
    target, stop = round_to_tick(tp_low_raw, tick), round_to_tick(cutloss_raw, tick, down=True)

    # ── Highest price that still earns min_rr ─────────────────────────────
    # (target - x) / (x - stop) >= min_rr  →  x <= (target + min_rr * stop) / (1 + min_rr)
    status = "active"
    if min_rr > 0:
        cap = round_to_tick((target + min_rr * stop) / (1 + min_rr), tick, down=True)
        if cap >= low > stop:
            high = min(high, cap)
        else:
            status = "low_rr"

    return {
        "entry_low":          low,
        "entry_high":         high,
        "tp_low":             target,
        "tp_high":            round_to_tick(tp_high_raw, tick),
        "cutloss":            stop,
        "trade_setup_status": status,
    }


def enrich_df_with_levels(df: pd.DataFrame, min_rr: float = MIN_RR) -> pd.DataFrame:
    """Apply compute_trading_levels to every row in a signals DataFrame.

    Adds columns:
        entry_low, entry_high, tp_low, tp_high, cutloss, trade_setup_status

    Existing level columns are overwritten.  All other columns are preserved.
    Safe to call on an empty DataFrame (returns it unchanged).

    Args:
        df     : Signals DataFrame (must have 'close', 'signal', optionally atr14/ma20/ma50).
        min_rr : Minimum Risk:Reward ratio after tick rounding (default 1.5).
                 Set to 0.0 to disable the check.

    Returns:
        DataFrame with 6 new columns appended.
    """
    if df.empty:
        for col in ["entry_low", "entry_high", "tp_low", "tp_high", "cutloss", "trade_setup_status"]:
            df[col] = None
        return df

    level_rows = df.apply(compute_trading_levels, axis=1, result_type="expand", min_rr=min_rr)

    # Drop existing level cols to avoid duplicates, then concat
    drop_cols = [c for c in level_rows.columns if c in df.columns]
    df = df.drop(columns=drop_cols)
    return pd.concat([df, level_rows], axis=1)


def _safe_float(val) -> float:
    """Convert value to float, return 0.0 on failure or NaN."""
    try:
        v = float(val)
        return 0.0 if (v != v) else v  # NaN check without importing math
    except (TypeError, ValueError):
        return 0.0
