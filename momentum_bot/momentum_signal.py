"""
Velissaris (2010) EMA Momentum Signal
======================================
Section III of the paper:

  "The signal is long the ETFs if the 5 day EMA is above the 60 day EMA
   for the previous 4 (or more) trading days. In all other scenarios,
   the signal is short."

Options translation:
  LONG  → BUY ATM CALL on the sector ETF  (bet the sector keeps rallying)
  SHORT → BUY ATM PUT  on the sector ETF  (bet the sector keeps falling)

The bot is always in the market for every ETF — either a call or a put.
A signal flip triggers closing the old option and opening the new one.
"""

import pandas as pd
from enum import Enum

from config import EMA_SHORT, EMA_LONG, EMA_CONFIRM_DAYS


class MomentumDirection(str, Enum):
    LONG  = "LONG"   # trending up   → BUY CALL
    SHORT = "SHORT"  # not trending  → BUY PUT


def compute_ema(prices: pd.Series, span: int) -> pd.Series:
    """Standard exponential moving average (eq. 14 of Velissaris 2010)."""
    return prices.ewm(span=span, adjust=False).mean()


def get_signal(prices: pd.Series) -> MomentumDirection:
    """
    Evaluate the 5/60-day EMA crossover for a single ETF price series.

    Returns LONG  if 5-EMA > 60-EMA for every one of the last
            EMA_CONFIRM_DAYS (default: 4) trading days.
    Returns SHORT otherwise.

    Falls back to SHORT when there is insufficient price history.
    """
    min_required = EMA_LONG + EMA_CONFIRM_DAYS
    if len(prices) < min_required:
        return MomentumDirection.SHORT

    ema_s = compute_ema(prices, EMA_SHORT)
    ema_l = compute_ema(prices, EMA_LONG)

    # Check each of the last EMA_CONFIRM_DAYS days (iloc[-1] = today, [-4] = 4 days ago)
    for i in range(1, EMA_CONFIRM_DAYS + 1):
        if ema_s.iloc[-i] <= ema_l.iloc[-i]:
            return MomentumDirection.SHORT

    return MomentumDirection.LONG
