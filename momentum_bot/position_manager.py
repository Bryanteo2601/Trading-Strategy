"""
Momentum Position Manager
==========================
Tracks one option leg per sector ETF.  Since the strategy is always in the
market (either a call or a put), the manager's job is to:
  - Record what option we're currently holding for each ETF.
  - Close / re-open when the EMA signal flips.
  - Enforce the 50% stop-loss on each open leg.

State is persisted to a JSON file so the bot survives restarts.
"""

import json
import logging
import os
from dataclasses import dataclass, asdict
from typing import Optional

from config import STOP_LOSS_PCT, POSITIONS_FILE

logger = logging.getLogger(__name__)


@dataclass
class MomentumLeg:
    """One option position on a single sector ETF."""
    ticker:        str
    direction:     str    # "LONG" (call) or "SHORT" (put)
    option_symbol: str
    qty:           int
    entry_price:   float  # mid-price premium paid per share


class MomentumPositionManager:

    def __init__(self):
        self.positions: dict[str, MomentumLeg] = {}   # ticker → leg
        self._load()

    # ── Queries ────────────────────────────────────────────────────────────
    def is_open(self, ticker: str) -> bool:
        return ticker in self.positions

    def get_direction(self, ticker: str) -> Optional[str]:
        leg = self.positions.get(ticker)
        return leg.direction if leg else None

    def open_count(self) -> int:
        return len(self.positions)

    # ── Open / Close ───────────────────────────────────────────────────────
    def open_position(self, leg: MomentumLeg):
        self.positions[leg.ticker] = leg
        self._save()
        logger.info(
            "OPEN   %-5s  %-5s  symbol=%-25s  qty=%d  entry=$%.2f",
            leg.ticker, leg.direction, leg.option_symbol, leg.qty, leg.entry_price,
        )

    def close_position(self, ticker: str, trader) -> bool:
        """Sell the existing leg for this ETF. Returns True on success."""
        leg = self.positions.get(ticker)
        if not leg:
            return False
        order = trader.sell_option(leg.option_symbol, leg.qty)
        if order:
            del self.positions[ticker]
            self._save()
            logger.info("CLOSE  %-5s  symbol=%s", ticker, leg.option_symbol)
            return True
        logger.error("Failed to close %s  symbol=%s", ticker, leg.option_symbol)
        return False

    # ── Stop-loss sweep ────────────────────────────────────────────────────
    def check_stop_losses(self, trader):
        """Close any leg that has lost ≥ STOP_LOSS_PCT of entry premium."""
        for ticker in list(self.positions.keys()):
            leg = self.positions[ticker]
            current = trader.get_option_price(leg.option_symbol)
            if current is None:
                continue
            loss_pct = (leg.entry_price - current) / leg.entry_price
            if loss_pct >= STOP_LOSS_PCT:
                logger.warning(
                    "Stop-loss  %-5s  loss=%.1f%%  entry=$%.2f  now=$%.2f",
                    ticker, loss_pct * 100, leg.entry_price, current,
                )
                self.close_position(ticker, trader)

    # ── Summary ────────────────────────────────────────────────────────────
    def summary(self) -> str:
        if not self.positions:
            return "Momentum positions: 0 open"
        lines = [f"Momentum positions: {len(self.positions)} open"]
        for t, leg in self.positions.items():
            lines.append(
                f"  {t:<5s}  {leg.direction:<5s}  {leg.option_symbol}  qty={leg.qty}"
            )
        return "\n".join(lines)

    # ── Persistence ────────────────────────────────────────────────────────
    def _save(self):
        try:
            with open(POSITIONS_FILE, "w") as f:
                json.dump({k: asdict(v) for k, v in self.positions.items()}, f, indent=2)
        except Exception as exc:
            logger.error("Failed to save momentum positions: %s", exc)

    def _load(self):
        if not os.path.exists(POSITIONS_FILE):
            return
        try:
            with open(POSITIONS_FILE) as f:
                data = json.load(f)
            for k, d in data.items():
                self.positions[k] = MomentumLeg(**d)
            logger.info(
                "Loaded %d momentum positions from %s",
                len(self.positions), POSITIONS_FILE,
            )
        except Exception as exc:
            logger.error("Failed to load momentum positions: %s", exc)
