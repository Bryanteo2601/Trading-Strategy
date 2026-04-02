"""
Position Manager
================
Tracks all open options positions, enforces stop-loss, and coordinates
CLOSE signals from the signal generator with actual sell orders.

State is kept in memory (and saved to a JSON file for crash recovery).
"""

import json
import logging
import os
from dataclasses import dataclass, field, asdict
from datetime import date
from typing import Optional

from config import STOP_LOSS_PCT
from signal_generator import Direction

logger = logging.getLogger(__name__)

STATE_FILE = "positions.json"


@dataclass
class Leg:
    """One option leg (call or put) belonging to a pair position."""
    ticker:        str
    option_type:   str
    option_symbol: str
    qty:           int
    entry_price:   float   # premium paid per share (option price)


@dataclass
class PairPosition:
    """Tracks the two-legged option trade for one pair."""
    pair_key:  str           # "AAPL_MSFT"
    direction: str           # Direction enum value
    legs:      list[Leg]
    open_date: str           # ISO date string
    closed:    bool = False


class PositionManager:
    """In-memory store of open pair positions with JSON persistence."""

    def __init__(self):
        self.positions: dict[str, PairPosition] = {}
        self._load()

    # ── Open ───────────────────────────────────────────────────────────────
    def open_position(
        self,
        pair_key:   str,
        direction:  Direction,
        legs:       list[Leg],
    ):
        if pair_key in self.positions and not self.positions[pair_key].closed:
            logger.info("Position already open for %s, skipping.", pair_key)
            return
        pos = PairPosition(
            pair_key  = pair_key,
            direction = direction.value,
            legs      = legs,
            open_date = str(date.today()),
        )
        self.positions[pair_key] = pos
        self._save()
        logger.info("Opened position for %s  direction=%s", pair_key, direction.value)

    # ── Close ──────────────────────────────────────────────────────────────
    def close_position(self, pair_key: str, trader) -> bool:
        """Sell all legs of a pair position. Returns True on success."""
        pos = self.positions.get(pair_key)
        if not pos or pos.closed:
            return False

        all_ok = True
        for leg in pos.legs:
            order = trader.sell_option(leg.option_symbol, leg.qty)
            if order is None:
                logger.error("Failed to close leg %s for pair %s", leg.option_symbol, pair_key)
                all_ok = False

        pos.closed = True
        self._save()
        logger.info("Closed position for %s (all_ok=%s)", pair_key, all_ok)
        return all_ok

    # ── Stop-loss check ────────────────────────────────────────────────────
    def check_stop_losses(self, trader):
        """
        Iterate open positions and close any leg that has lost > STOP_LOSS_PCT
        of its premium (the whole pair position is closed).
        """
        for pair_key, pos in list(self.positions.items()):
            if pos.closed:
                continue
            for leg in pos.legs:
                current = trader.get_option_price(leg.option_symbol)
                if current is None:
                    continue
                loss_pct = (leg.entry_price - current) / leg.entry_price
                if loss_pct >= STOP_LOSS_PCT:
                    logger.warning(
                        "Stop-loss triggered for %s  leg=%s  loss=%.1f%%",
                        pair_key, leg.option_symbol, loss_pct * 100,
                    )
                    self.close_position(pair_key, trader)
                    break

    # ── Queries ────────────────────────────────────────────────────────────
    def is_open(self, pair_key: str) -> bool:
        pos = self.positions.get(pair_key)
        return pos is not None and not pos.closed

    def get_direction(self, pair_key: str) -> Optional[Direction]:
        pos = self.positions.get(pair_key)
        if pos and not pos.closed:
            return Direction(pos.direction)
        return None

    def open_pair_count(self) -> int:
        return sum(1 for p in self.positions.values() if not p.closed)

    def summary(self) -> str:
        lines = [f"Open positions: {self.open_pair_count()}"]
        for pk, pos in self.positions.items():
            if not pos.closed:
                legs_str = ", ".join(f"{l.ticker} {l.option_type.upper()}" for l in pos.legs)
                lines.append(f"  {pk}  [{pos.direction}]  legs: {legs_str}")
        return "\n".join(lines)

    # ── Persistence ────────────────────────────────────────────────────────
    def _save(self):
        try:
            data = {}
            for k, p in self.positions.items():
                d = asdict(p)
                data[k] = d
            with open(STATE_FILE, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as exc:
            logger.error("Failed to save positions: %s", exc)

    def _load(self):
        if not os.path.exists(STATE_FILE):
            return
        try:
            with open(STATE_FILE) as f:
                data = json.load(f)
            for k, d in data.items():
                legs = [Leg(**l) for l in d.pop("legs")]
                self.positions[k] = PairPosition(legs=legs, **d)
            logger.info("Loaded %d saved positions from %s", len(self.positions), STATE_FILE)
        except Exception as exc:
            logger.error("Failed to load positions: %s", exc)
