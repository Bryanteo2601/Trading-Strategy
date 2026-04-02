"""
Signal Generator  (GGR threshold  +  OU-optimal sizing)
========================================================
Combines two strategies:

1. GGR threshold rule (Krauss 2015)
   ─────────────────────────────────
   OPEN  when |z-score| > ENTRY_SIGMA  (2σ guard)
   CLOSE when |z-score| < EXIT_SIGMA   (0.5σ mean-reversion)
   Direction: z > 0 → SHORT A / LONG B   (PUT on A + CALL on B)
              z < 0 → LONG A / SHORT B   (CALL on A + PUT on B)

2. OU-optimal position sizing (Guijarro-Ordonez 2019, Theorem 3.2)
   ──────────────────────────────────────────────────────────────────
   Mean-variance optimal dollar allocation per pair:

       π*(t) = [a(μ - X_t) - r·p] / (γ·σ²) · e^{r·(T-t)}

   where:
       a     = OU mean-reversion speed
       μ     = OU long-run mean of spread
       X_t   = current spread value
       σ²    = variance of daily spread innovations
       γ     = risk-aversion parameter
       r     = daily risk-free rate (annual / 252)
       p     = 1  (unit market-neutral portfolio cost, simplified)
       T-t   = trading days remaining in the 6-month window

   The absolute value of π* gives the total dollar amount to split
   evenly between the two option legs.  It is capped at CAPITAL_PER_PAIR.
   If OU params are unavailable, falls back to the fixed CAPITAL_PER_PAIR.
"""

import logging
import math
from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import Optional

from config import (
    ENTRY_SIGMA, EXIT_SIGMA,
    CAPITAL_PER_PAIR, CAPITAL_PER_LEG,
    RISK_AVERSION, RISK_FREE_RATE,
    TRADING_MONTHS,
)
from formation import PairStats

logger = logging.getLogger(__name__)

# Convert annual risk-free rate to a daily rate
_DAILY_R = RISK_FREE_RATE / 252


class Direction(str, Enum):
    LONG_A_SHORT_B = "LONG_A_SHORT_B"   # z < -2σ  →  CALL on A, PUT on B
    SHORT_A_LONG_B = "SHORT_A_LONG_B"   # z > +2σ  →  PUT on A, CALL on B


@dataclass
class Signal:
    pair:           PairStats
    action:         str            # "OPEN" | "CLOSE" | "HOLD"
    direction:      Optional[Direction]
    spread:         float          # current spread value
    z_score:        float          # (spread - mean) / σ
    position_size:  float          # total $ to allocate (split 50/50 per leg)


class SignalGenerator:

    def evaluate(
        self,
        pair:           PairStats,
        price_a:        float,
        price_b:        float,
        ref_price_a:    float,
        ref_price_b:    float,
        already_open:   bool,
        open_direction: Optional[Direction] = None,
        trading_start:  Optional[date]      = None,
    ) -> Signal:
        """
        Evaluate a single pair and return a Signal.

        Parameters
        ----------
        price_a / price_b        : current prices
        ref_price_a / ref_price_b: prices at trading-period start
        already_open             : whether a position is already open
        open_direction           : direction of the open position (if any)
        trading_start            : date the trading period began (for T-t)
        """
        norm_a = price_a / ref_price_a
        norm_b = price_b / ref_price_b
        spread = norm_a - norm_b
        z      = (spread - pair.spread_mean) / (pair.spread_std or 1e-9)

        pos_size = self._ou_position_size(pair, spread, trading_start)

        if already_open:
            if abs(z) < EXIT_SIGMA:
                return Signal(pair=pair, action="CLOSE",
                              direction=open_direction, spread=spread,
                              z_score=z, position_size=0.0)
            return Signal(pair=pair, action="HOLD",
                          direction=open_direction, spread=spread,
                          z_score=z, position_size=pos_size)

        if z > ENTRY_SIGMA:
            return Signal(pair=pair, action="OPEN",
                          direction=Direction.SHORT_A_LONG_B,
                          spread=spread, z_score=z, position_size=pos_size)
        if z < -ENTRY_SIGMA:
            return Signal(pair=pair, action="OPEN",
                          direction=Direction.LONG_A_SHORT_B,
                          spread=spread, z_score=z, position_size=pos_size)

        return Signal(pair=pair, action="HOLD",
                      direction=None, spread=spread,
                      z_score=z, position_size=pos_size)

    # ── OU-optimal position sizing ─────────────────────────────────────────
    def _ou_position_size(
        self,
        pair:          PairStats,
        current_spread: float,
        trading_start: Optional[date],
    ) -> float:
        """
        Compute |π*(t)| = |[a(μ - X_t) - r·p] / (γ·σ²)| · e^{r·(T-t)}

        Capped at CAPITAL_PER_PAIR.  Falls back to CAPITAL_PER_PAIR if OU
        params are missing or produce a degenerate result.
        """
        if pair.ou is None or pair.ou.sigma <= 0:
            return CAPITAL_PER_PAIR

        a     = pair.ou.a
        mu    = pair.ou.mu
        sigma = pair.ou.sigma
        r     = _DAILY_R
        gamma = RISK_AVERSION

        # Days remaining in 6-month trading window
        if trading_start is not None:
            days_elapsed  = (date.today() - trading_start).days
            days_total    = TRADING_MONTHS * 30
            days_remaining = max(days_total - days_elapsed, 1)
        else:
            days_remaining = TRADING_MONTHS * 30   # start of period

        # Mean-variance optimal: π* = [a(μ - X) - r·p] / (γ·σ²) · e^{r·(T-t)}
        # p = 1 (simplified unit market-neutral portfolio)
        numerator  = a * (mu - current_spread) - r * 1.0
        denominator = gamma * (sigma ** 2)

        if abs(denominator) < 1e-12:
            return CAPITAL_PER_PAIR

        pi_star = (numerator / denominator) * math.exp(r * days_remaining)

        # Take absolute value (direction is handled separately by z-score sign)
        dollar_size = abs(pi_star)

        # Cap at CAPITAL_PER_PAIR; enforce a minimum of CAPITAL_PER_LEG
        dollar_size = max(CAPITAL_PER_LEG, min(dollar_size, CAPITAL_PER_PAIR))

        logger.debug(
            "OU sizing (%s/%s): a=%.3f μ=%.4f X=%.4f σ=%.4f "
            "→ π*=%.2f  capped=%.2f  days_rem=%d",
            pair.ticker_a, pair.ticker_b,
            a, mu, current_spread, sigma,
            pi_star, dollar_size, days_remaining,
        )

        return dollar_size
