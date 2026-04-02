"""
PCA Bot Position Manager
========================
Tracks one option leg per stock.

Exit logic:
  - SIGNAL-BASED ONLY: close when |s-score| < EXIT_SVALUE (mean reversion achieved)
  - Stop-loss: close if option premium falls ≥ STOP_LOSS_PCT from entry
  - NO time-based closing

State is persisted to JSON so the bot survives restarts.
"""

import json
import logging
import os
from dataclasses import dataclass, asdict
from typing import Optional

from config import STOP_LOSS_PCT, EXIT_SVALUE, EXIT_SVALUE_ADVERSE_REGIME, POSITIONS_FILE

logger = logging.getLogger(__name__)


@dataclass
class PCALeg:
    """One option position on a single stock."""
    ticker:        str
    direction:     str    # "LONG" (call, s < −threshold) or "SHORT" (put, s > +threshold)
    option_symbol: str
    qty:           int
    entry_price:   float  # mid-price premium paid per share
    entry_s_score: float  # s-score at entry (for reference / logging)


class PCAPositionManager:

    def __init__(self):
        self.positions: dict[str, PCALeg] = {}   # ticker → leg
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
    def open_position(self, leg: PCALeg):
        self.positions[leg.ticker] = leg
        self._save()
        logger.info(
            "OPEN   %-6s  %-5s  symbol=%-25s  qty=%d  entry=$%.2f  s=%.2f",
            leg.ticker, leg.direction, leg.option_symbol,
            leg.qty, leg.entry_price, leg.entry_s_score,
        )

    def close_position(self, ticker: str, trader, reason: str = "signal") -> bool:
        """Sell the existing leg. Returns True on success."""
        leg = self.positions.get(ticker)
        if not leg:
            return False

        # Fetch mid-price for a limit sell; fall back to market only if unavailable.
        limit_px = trader.get_option_price(leg.option_symbol)
        if limit_px and limit_px > 0:
            limit_px = round(limit_px, 2)
        else:
            logger.warning("No quote for %s — using market order for exit", leg.option_symbol)
            limit_px = None

        order = trader.sell_option(leg.option_symbol, leg.qty, limit_price=limit_px)
        if order:
            del self.positions[ticker]
            self._save()
            logger.info(
                "CLOSE  %-6s  reason=%-10s  symbol=%s  limit=$%.2f",
                ticker, reason, leg.option_symbol, limit_px or 0,
            )
            return True
        logger.error("Failed to close %s  symbol=%s", ticker, leg.option_symbol)
        return False

    # ── Signal-based exit sweep ────────────────────────────────────────────
    def check_exits(self, s_scores: dict[str, float], trader, regime: dict = None) -> None:
        """
        Close any leg whose s-score has reverted below EXIT_SVALUE.
        Uses a tighter threshold when the macro trend works against the position.
        """
        trend = regime.get("trend_20d", 0.0) if regime else 0.0
        for ticker in list(self.positions.keys()):
            leg = self.positions[ticker]
            s = s_scores.get(ticker)
            if s is None:
                continue
            # Tighten exit threshold when macro is adverse to this position direction
            against_trend = (
                (leg.direction == "LONG" and trend < 0) or   # call, market falling
                (leg.direction == "SHORT" and trend > 0)      # put, market rising
            )
            threshold = EXIT_SVALUE_ADVERSE_REGIME if (regime and against_trend) else EXIT_SVALUE
            if abs(s) < threshold:
                reason = "reversion-adverse-regime" if (regime and against_trend) else "reversion"
                logger.info(
                    "EXIT   %-6s  s=%.2f  (below %.2f, %s)",
                    ticker, s, threshold, reason,
                )
                self.close_position(ticker, trader, reason=reason)

    # ── Stop-loss sweep ────────────────────────────────────────────────────
    def check_stop_losses(self, trader) -> None:
        """Close any leg that has lost ≥ STOP_LOSS_PCT of entry premium."""
        for ticker in list(self.positions.keys()):
            leg = self.positions[ticker]
            current = trader.get_option_price(leg.option_symbol)
            if current is None:
                continue
            loss_pct = (leg.entry_price - current) / leg.entry_price
            if loss_pct >= STOP_LOSS_PCT:
                logger.warning(
                    "STOP   %-6s  loss=%.1f%%  entry=$%.2f  now=$%.2f",
                    ticker, loss_pct * 100, leg.entry_price, current,
                )
                self.close_position(ticker, trader, reason="stop-loss")

    # ── Summary ────────────────────────────────────────────────────────────
    def summary(self) -> str:
        if not self.positions:
            return "PCA positions: 0 open"
        lines = [f"PCA positions: {len(self.positions)} open"]
        for t, leg in self.positions.items():
            lines.append(
                f"  {t:<6s}  {leg.direction:<5s}  {leg.option_symbol}  "
                f"qty={leg.qty}  entry=${leg.entry_price:.2f}  "
                f"entry_s={leg.entry_s_score:.2f}"
            )
        return "\n".join(lines)

    # ── Persistence ────────────────────────────────────────────────────────
    def _save(self):
        try:
            with open(POSITIONS_FILE, "w") as f:
                json.dump({k: asdict(v) for k, v in self.positions.items()}, f, indent=2)
        except Exception as exc:
            logger.error("Failed to save PCA positions: %s", exc)

    def _load(self):
        if not os.path.exists(POSITIONS_FILE):
            return
        try:
            with open(POSITIONS_FILE) as f:
                data = json.load(f)
            for k, d in data.items():
                self.positions[k] = PCALeg(**d)
            logger.info(
                "Loaded %d PCA positions from %s",
                len(self.positions), POSITIONS_FILE,
            )
        except Exception as exc:
            logger.error("Failed to load PCA positions: %s", exc)
