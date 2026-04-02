"""
Order execution layer using the alpaca-py SDK.

Supports:
  - Buying option contracts (limit orders at mid-price)
  - Selling / closing option positions
  - Querying current positions
  - Querying latest stock quotes
  - Querying latest option prices (via REST, v1beta1)
"""

import logging
import math
from typing import Optional

import requests
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestTradeRequest

from config import (
    ALPACA_API_KEY, ALPACA_API_SECRET, DATA_URL,
    CAPITAL_PER_LEG,
)

logger = logging.getLogger(__name__)

# v1beta1 options data endpoint (not v2)
_OPTIONS_DATA_URL = f"{DATA_URL}/v1beta1/options"

_DATA_HEADERS = {
    "APCA-API-KEY-ID":     ALPACA_API_KEY,
    "APCA-API-SECRET-KEY": ALPACA_API_SECRET,
    "accept":              "application/json",
}


class AlpacaTrader:
    """Wrapper around the alpaca-py SDK for trading and market data."""

    def __init__(self):
        self._trading = TradingClient(
            api_key=ALPACA_API_KEY,
            secret_key=ALPACA_API_SECRET,
            paper=True,
        )
        self._data = StockHistoricalDataClient(
            api_key=ALPACA_API_KEY,
            secret_key=ALPACA_API_SECRET,
        )

    # ── Account ────────────────────────────────────────────────────────────────
    def get_account(self) -> dict:
        """Return account info including buying power."""
        try:
            acct = self._trading.get_account()
            return {
                "buying_power": acct.buying_power,
                "equity":       acct.equity,
                "cash":         acct.cash,
                "trading_blocked": acct.trading_blocked,
            }
        except Exception as exc:
            logger.error("Failed to fetch account: %s", exc)
            return {}

    # ── Equity quotes ──────────────────────────────────────────────────────────
    def get_latest_prices(self, tickers: list[str]) -> dict[str, float]:
        """Return {ticker: latest_trade_price} for a list of equity tickers."""
        try:
            req = StockLatestTradeRequest(symbol_or_symbols=tickers)
            trades = self._data.get_stock_latest_trade(req)
            return {sym: float(trade.price) for sym, trade in trades.items()}
        except Exception as exc:
            logger.error("Failed to fetch latest prices: %s", exc)
            return {}

    # ── Option mid-price ───────────────────────────────────────────────────────
    def get_option_price(self, option_symbol: str) -> Optional[float]:
        """
        Fetch the bid/ask mid-price for an option contract.
        Uses v1beta1/options/quotes/latest — more reliable than last trade
        for options that may not have traded recently.
        Falls back to latest trade price if no quote is available.
        """
        try:
            resp = requests.get(
                f"{_OPTIONS_DATA_URL}/quotes/latest",
                headers=_DATA_HEADERS,
                params={"symbols": option_symbol, "feed": "indicative"},
                timeout=10,
            )
            resp.raise_for_status()
            quotes = resp.json().get("quotes", {})
            entry = quotes.get(option_symbol)
            if entry:
                bid = float(entry.get("bp", 0) or 0)
                ask = float(entry.get("ap", 0) or 0)
                if bid > 0 and ask > 0:
                    return (bid + ask) / 2
                if ask > 0:
                    return ask
        except Exception as exc:
            logger.warning("Quote fetch failed for %s, trying latest trade: %s", option_symbol, exc)

        # Fallback: latest trade
        try:
            resp = requests.get(
                f"{_OPTIONS_DATA_URL}/trades/latest",
                headers=_DATA_HEADERS,
                params={"symbols": option_symbol},
                timeout=10,
            )
            resp.raise_for_status()
            trades = resp.json().get("trades", {})
            entry = trades.get(option_symbol)
            if entry:
                return float(entry["p"])
        except Exception as exc:
            logger.error("Failed to get option price for %s: %s", option_symbol, exc)

        return None

    # ── Orders ─────────────────────────────────────────────────────────────────
    def buy_option(self, option_symbol: str, option_price: float) -> Optional[dict]:
        """
        Place a market buy order sized by CAPITAL_PER_LEG (fixed sizing fallback).
        Prefer buy_option_qty when OU-optimal sizing is available.
        """
        if option_price <= 0:
            logger.error("Invalid option price %.2f for %s", option_price, option_symbol)
            return None
        cost_per_contract = option_price * 100
        qty = max(1, math.floor(CAPITAL_PER_LEG / cost_per_contract))
        return self._place_order(option_symbol, OrderSide.BUY, qty)

    def buy_option_qty(
        self, option_symbol: str, qty: int, limit_price: Optional[float] = None
    ) -> Optional[dict]:
        """
        Place a buy order for an explicit number of contracts.
        If limit_price is given, places a limit order at that price (mid-price).
        Otherwise falls back to a market order.
        """
        if qty < 1:
            logger.error("Invalid qty %d for %s", qty, option_symbol)
            return None
        return self._place_order(option_symbol, OrderSide.BUY, qty, limit_price)

    def buy_option_limit(
        self, option_symbol: str, qty: int, limit_price: float
    ) -> Optional[dict]:
        """Convenience wrapper for explicit limit buy orders."""
        return self.buy_option_qty(option_symbol, qty, limit_price=limit_price)

    def sell_option(
        self, option_symbol: str, qty: int, limit_price: Optional[float] = None
    ) -> Optional[dict]:
        """Close (sell) an existing option position. Uses limit at mid if provided."""
        return self._place_order(option_symbol, OrderSide.SELL, qty, limit_price)

    def _place_order(
        self, symbol: str, side: OrderSide, qty: int,
        limit_price: Optional[float] = None,
    ) -> Optional[dict]:
        try:
            if limit_price is not None and limit_price > 0:
                req = LimitOrderRequest(
                    symbol=symbol,
                    qty=qty,
                    side=side,
                    time_in_force=TimeInForce.DAY,
                    limit_price=round(float(limit_price), 2),
                )
                order_type = f"LIMIT@{round(float(limit_price), 2):.2f}"
            else:
                req = MarketOrderRequest(
                    symbol=symbol,
                    qty=qty,
                    side=side,
                    time_in_force=TimeInForce.DAY,
                )
                order_type = "MARKET"
            order = self._trading.submit_order(req)
            logger.info(
                "Order placed  type=%s  side=%s  symbol=%s  qty=%s  id=%s",
                order_type, side.value, symbol, qty, order.id,
            )
            return {"id": str(order.id), "qty": str(qty), "symbol": symbol}
        except Exception as exc:
            logger.error("Order failed for %s: %s", symbol, exc)
            return None

    # ── Positions ──────────────────────────────────────────────────────────────
    def get_positions(self) -> list[dict]:
        """Return all open positions."""
        try:
            positions = self._trading.get_all_positions()
            return [
                {"symbol": p.symbol, "qty": p.qty, "market_value": p.market_value}
                for p in positions
            ]
        except Exception as exc:
            logger.error("Failed to fetch positions: %s", exc)
            return []
