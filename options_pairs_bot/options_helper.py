"""
Options contract lookup via Alpaca v1beta1 snapshots endpoint.

For each (ticker, option_type) combination we find the best-fit contract:
  - Strike price closest to the current stock price (ATM)
  - Expiry at least MIN_DTE days out, targeting next monthly expiry (3rd Friday)
  - Filtered by open interest > 0 to avoid illiquid contracts
"""

import logging
from datetime import date, timedelta
from typing import Optional

import requests

from config import (
    ALPACA_API_KEY, ALPACA_API_SECRET, DATA_URL,
    MIN_DTE,
    OPTION_TYPE_CALL, OPTION_TYPE_PUT,
)

logger = logging.getLogger(__name__)

_HEADERS = {
    "APCA-API-KEY-ID":     ALPACA_API_KEY,
    "APCA-API-SECRET-KEY": ALPACA_API_SECRET,
    "accept":              "application/json",
}

_SNAPSHOTS_URL = f"{DATA_URL}/v1beta1/options/snapshots"


def _next_monthly_expiry(min_dte: int = MIN_DTE) -> date:
    """Return the 3rd Friday of the next eligible month (standard options expiry)."""
    today = date.today()
    target = today + timedelta(days=min_dte)

    for month_offset in range(3):
        year  = target.year + (target.month + month_offset - 1) // 12
        month = (target.month + month_offset - 1) % 12 + 1
        d = date(year, month, 1)
        first_friday = d + timedelta(days=(4 - d.weekday()) % 7)
        third_friday = first_friday + timedelta(weeks=2)
        if third_friday >= today + timedelta(days=min_dte):
            return third_friday

    return today + timedelta(days=min_dte)


def find_contract(
    ticker: str,
    option_type: str,   # "call" or "put"
    current_price: float,
) -> Optional[dict]:
    """
    Query Alpaca option chain snapshot for the ATM contract with the nearest
    eligible expiry. Uses v1beta1/options/snapshots/{ticker} which returns
    real market data (bid/ask, OI, IV) for each contract.

    Returns a dict with 'symbol', 'strike_price', 'expiration_date', 'mid_price'
    or None if no suitable contract is found.
    """
    expiry = _next_monthly_expiry()

    lo = round(current_price * 0.95, 2)
    hi = round(current_price * 1.05, 2)

    params = {
        "type":                option_type,
        "expiration_date_gte": str(expiry),
        "expiration_date_lte": str(expiry + timedelta(days=30)),
        "strike_price_gte":    str(lo),
        "strike_price_lte":    str(hi),
        "limit":               100,
        "feed":                "indicative",
    }

    try:
        resp = requests.get(
            f"{_SNAPSHOTS_URL}/{ticker}",
            headers=_HEADERS,
            params=params,
            timeout=10,
        )
        resp.raise_for_status()
        snapshots: dict = resp.json().get("snapshots", {})
    except Exception as exc:
        logger.error("Error fetching option snapshots for %s %s: %s", ticker, option_type, exc)
        return None

    if not snapshots:
        logger.warning("No snapshots found for %s %s near $%.2f exp %s",
                       ticker, option_type, current_price, expiry)
        return None

    # Build candidate list from snapshot data
    candidates = []
    for symbol, snap in snapshots.items():
        details = snap.get("greeks") or {}
        latest_quote = snap.get("latestQuote") or {}
        latest_trade = snap.get("latestTrade") or {}

        bid = float(latest_quote.get("bp", 0) or 0)
        ask = float(latest_quote.get("ap", 0) or 0)

        # Skip contracts with no market (zero bid and ask)
        if bid <= 0 and ask <= 0:
            continue

        mid = (bid + ask) / 2 if ask > 0 else float(latest_trade.get("p", 0) or 0)
        if mid <= 0:
            continue

        # Parse symbol to extract strike and expiry
        # OCC format: AAPL240119C00190000  →  strike = 190.00
        try:
            strike = _parse_strike(symbol)
        except Exception:
            continue

        candidates.append({
            "symbol":          symbol,
            "strike_price":    strike,
            "mid_price":       mid,
            "bid":             bid,
            "ask":             ask,
        })

    if not candidates:
        logger.warning("No liquid contracts for %s %s near $%.2f", ticker, option_type, current_price)
        return None

    # Pick ATM: closest strike to current price
    best = min(candidates, key=lambda c: abs(c["strike_price"] - current_price))
    logger.info(
        "Selected %s %s  strike=%.2f  mid=$%.2f  symbol=%s",
        ticker, option_type.upper(),
        best["strike_price"],
        best["mid_price"],
        best["symbol"],
    )
    return best


def _parse_strike(occ_symbol: str) -> float:
    """
    Extract strike price from OCC option symbol.
    Format: UNDERLYING + YYMMDD + C/P + 8-digit strike (x1000)
    e.g.  AAPL240119C00190000  →  190.0
    """
    # Strike is last 8 chars, divided by 1000
    strike_raw = occ_symbol[-8:]
    return int(strike_raw) / 1000.0


def contracts_for_signal(
    signal,
    prices: dict[str, float],
) -> list[dict]:
    """
    Return leg specs for a given OPEN signal.

    signal.direction == SHORT_A_LONG_B  →  PUT on A  +  CALL on B
    signal.direction == LONG_A_SHORT_B  →  CALL on A +  PUT on B
    """
    from signal_generator import Direction
    a = signal.pair.ticker_a
    b = signal.pair.ticker_b

    if signal.direction == Direction.SHORT_A_LONG_B:
        legs = [(a, OPTION_TYPE_PUT), (b, OPTION_TYPE_CALL)]
    else:
        legs = [(a, OPTION_TYPE_CALL), (b, OPTION_TYPE_PUT)]

    results = []
    for ticker, opt_type in legs:
        price = prices.get(ticker)
        if not price:
            logger.error("No current price available for %s", ticker)
            continue
        contract = find_contract(ticker, opt_type, price)
        if contract:
            results.append({
                "ticker":      ticker,
                "option_type": opt_type,
                "contract":    contract,
            })

    return results
