"""
Historical daily close price fetcher using yfinance.
Returns a pandas DataFrame of adjusted closes indexed by date.
"""

import logging
from datetime import date, timedelta

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


def fetch_prices(tickers: list[str], months: int) -> pd.DataFrame:
    """
    Download `months` worth of daily adjusted close prices for `tickers`.

    Returns
    -------
    pd.DataFrame  shape (trading_days, len(tickers)), columns = ticker symbols
                  rows with ANY NaN dropped.
    """
    end   = date.today()
    start = end - timedelta(days=int(months * 31))

    logger.info("Fetching %d months of data for %d tickers …", months, len(tickers))
    raw = yf.download(
        tickers,
        start=str(start),
        end=str(end),
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    # yfinance 1.x returns MultiIndex (PriceField, Ticker); extract Close level
    if isinstance(raw.columns, pd.MultiIndex):
        raw = raw["Close"]
    elif "Close" in raw.columns:
        raw = raw[["Close"]]
    # else raw is already a Close-only DataFrame (shouldn't happen)

    # Ensure column names are plain ticker strings (not a MultiIndex)
    raw.columns = [str(c) for c in raw.columns]

    # Keep only tickers with complete data
    raw = raw.dropna(axis=1, how="all").dropna(axis=0, how="any")

    valid   = raw.columns.tolist()
    dropped = set(tickers) - set(valid)
    if dropped:
        logger.warning("Dropped %d tickers with insufficient data: %s", len(dropped), dropped)

    logger.info("Price matrix shape: %s", raw.shape)
    return raw
