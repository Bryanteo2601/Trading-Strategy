"""
GGR Formation Engine  +  OU Parameter Estimation
==================================================
Step 1  (GGR, Krauss 2015):
    Normalise prices, compute SSD for every pair, keep TOP_N_PAIRS by min SSD.

Step 2  (Guijarro-Ordonez 2019, Assumption 3):
    For each selected pair, fit a 1-D Ornstein-Uhlenbeck process to the
    formation-period spread.  The OU parameters (a, μ, σ) are stored on
    PairStats and later used for optimal position sizing.

    Pairs whose estimated half-life falls outside [OU_MIN_HALF_LIFE,
    OU_MAX_HALF_LIFE] are discarded after the SSD selection step, because
    they either revert too fast (noise) or too slowly (no edge in 6 months).
"""

import logging
from itertools import combinations
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from config import (
    FORMATION_MONTHS, TOP_N_PAIRS,
    OU_MIN_HALF_LIFE, OU_MAX_HALF_LIFE,
)
from data_fetcher import fetch_prices
from universe import UNIVERSE
from ou_estimator import fit_ou, OUParams

logger = logging.getLogger(__name__)


@dataclass
class PairStats:
    """All statistics required to trade a single pair during the trading period."""
    ticker_a: str
    ticker_b: str
    ssd:        float
    spread_mean: float
    spread_std:  float
    norm_prices_a: pd.Series
    norm_prices_b: pd.Series
    # OU parameters fitted during formation (Guijarro-Ordonez 2019)
    ou: Optional[OUParams] = field(default=None, repr=False)


def _normalise(prices: pd.DataFrame) -> pd.DataFrame:
    return prices / prices.iloc[0]


def _ssd(pa: pd.Series, pb: pd.Series) -> float:
    return float(np.sum((pa.values - pb.values) ** 2))


class FormationEngine:

    def __init__(self):
        self.pairs: list[PairStats] = []

    def run(self) -> list[PairStats]:
        prices = fetch_prices(UNIVERSE, FORMATION_MONTHS)
        norm   = _normalise(prices)
        tickers = norm.columns.tolist()

        logger.info("Computing SSD for %d pairs …", len(tickers) * (len(tickers) - 1) // 2)

        candidates = []
        for a, b in combinations(tickers, 2):
            spread = norm[a] - norm[b]
            d = _ssd(norm[a], norm[b])
            candidates.append(PairStats(
                ticker_a      = a,
                ticker_b      = b,
                ssd           = d,
                spread_mean   = float(spread.mean()),
                spread_std    = float(spread.std()),
                norm_prices_a = norm[a],
                norm_prices_b = norm[b],
            ))

        # ── Step 1: GGR — select top-N by SSD ─────────────────────────────
        candidates.sort(key=lambda p: p.ssd)
        top = candidates[:TOP_N_PAIRS]

        # ── Step 2: Fit OU and filter by half-life ─────────────────────────
        accepted = []
        for p in top:
            spread = p.norm_prices_a - p.norm_prices_b
            ou = fit_ou(spread)
            p.ou = ou

            if not (OU_MIN_HALF_LIFE <= ou.half_life_days <= OU_MAX_HALF_LIFE):
                logger.info(
                    "Pair (%s, %s) discarded: OU half-life=%.1f days outside [%d, %d]",
                    p.ticker_a, p.ticker_b, ou.half_life_days,
                    OU_MIN_HALF_LIFE, OU_MAX_HALF_LIFE,
                )
                continue
            accepted.append(p)

        # If filtering removed too many, backfill from the rest of the SSD list
        if len(accepted) < TOP_N_PAIRS:
            extras = candidates[TOP_N_PAIRS:]
            for p in extras:
                if len(accepted) >= TOP_N_PAIRS:
                    break
                spread = p.norm_prices_a - p.norm_prices_b
                ou = fit_ou(spread)
                p.ou = ou
                if OU_MIN_HALF_LIFE <= ou.half_life_days <= OU_MAX_HALF_LIFE:
                    accepted.append(p)

        self.pairs = accepted[:TOP_N_PAIRS]

        logger.info("Final pair selection (%d pairs):", len(self.pairs))
        for i, p in enumerate(self.pairs, 1):
            logger.info(
                "  %2d. (%s, %s)  SSD=%.4f  σ=%.4f  OU: a=%.3f  μ=%.4f  half-life=%.1fd",
                i, p.ticker_a, p.ticker_b, p.ssd, p.spread_std,
                p.ou.a, p.ou.mu, p.ou.half_life_days,
            )

        return self.pairs
