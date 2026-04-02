"""
Velissaris (2010) Sector ETF Momentum Options Bot
===================================================
Second strategy running concurrently with the GGR + OU pairs bot.

Strategy (paper Section III)
─────────────────────────────
  EMA signal per sector ETF:
    LONG  if 5-day EMA > 60-day EMA for the previous 4+ trading days
    SHORT otherwise

  This bot is ALWAYS in the market for every sector ETF —
  either holding a call (LONG) or a put (SHORT).

Options translation
────────────────────
  LONG  signal → BUY ATM CALL (~45 DTE)
  SHORT signal → BUY ATM PUT  (~45 DTE)
  Signal flip  → Close current option, open new one
  Stop-loss    → Close if option loses ≥ 50 % of premium

Capital (Velissaris 2010 allocation: 50 % momentum, 5 % per sector)
─────────────────────────────────────────────────────────────────────
  $10,000 total momentum budget  →  $1,000 per sector ETF

Usage
──────
  cd momentum_bot
  python bot.py           # live polling loop (Ctrl+C to stop)
  python bot.py --once    # single scan then exit (testing)
"""

import argparse
import logging
import os
import sys
import time

import pandas as pd
import yfinance as yf

# ── Path setup: import trader / options_helper from sibling pairs bot ──────
# momentum_bot/config.py is in sys.path[0] (Python adds the script's dir).
# We insert the pairs bot dir at [1] so its modules are importable, but our
# config.py still shadows options_pairs_bot/config.py for all shared vars.
_PAIRS_BOT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "../options_pairs_bot",
)
sys.path.insert(1, _PAIRS_BOT_DIR)

from trader import AlpacaTrader                          # noqa: E402
from options_helper import find_contract                  # noqa: E402

from config import (                                      # noqa: E402
    SECTOR_ETFS, CAPITAL_PER_ETF,
    POLL_INTERVAL_SEC, LOG_FILE, LOG_LEVEL,
)
from momentum_signal import get_signal, MomentumDirection # noqa: E402
from position_manager import MomentumPositionManager, MomentumLeg  # noqa: E402

# ── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE),
    ],
)
logger = logging.getLogger(__name__)


# ── Data ──────────────────────────────────────────────────────────────────

def fetch_history(tickers: list[str]) -> pd.DataFrame:
    """Fetch one year of daily closing prices for the sector ETFs."""
    try:
        raw = yf.download(tickers, period="1y", auto_adjust=True, progress=False)
        if isinstance(raw.columns, pd.MultiIndex):
            prices = raw["Close"]
        elif "Close" in raw.columns:
            prices = raw[["Close"]].rename(columns={"Close": tickers[0]})
        else:
            prices = raw
        prices.columns = [str(c) for c in prices.columns]
        return prices.dropna(how="all")
    except Exception as exc:
        logger.error("Failed to fetch price history: %s", exc)
        return pd.DataFrame()


# ── Core scan ─────────────────────────────────────────────────────────────

def run_scan(
    prices:  pd.DataFrame,
    trader:  AlpacaTrader,
    pos_mgr: MomentumPositionManager,
):
    """
    Single scan pass over all 10 sector ETFs:
      1. Compute EMA signal from daily close history.
      2. If signal differs from current position (or no position) → act.
         - Close existing option if present.
         - Open new call (LONG) or put (SHORT).
      3. Stop-loss sweep.
    """
    spot_prices = trader.get_latest_prices(SECTOR_ETFS)

    for etf in SECTOR_ETFS:
        if etf not in prices.columns:
            logger.warning("No price history for %s, skipping.", etf)
            continue

        series    = prices[etf].dropna()
        signal    = get_signal(series)
        opt_type  = "call" if signal == MomentumDirection.LONG else "put"

        spot = spot_prices.get(etf)
        if not spot or spot <= 0:
            logger.warning("No spot price for %s, skipping.", etf)
            continue

        current_dir = pos_mgr.get_direction(etf)

        # Already correctly positioned — nothing to do
        if current_dir == signal.value:
            logger.debug("%-5s  signal=%-5s  (holding)", etf, signal.value)
            continue

        # Signal changed (or no position yet): close old leg if open
        if pos_mgr.is_open(etf):
            logger.info("%-5s  signal flipped %s → %s — closing", etf, current_dir, signal.value)
            pos_mgr.close_position(etf, trader)

        # Open new leg
        contract = find_contract(etf, opt_type, spot)
        if not contract:
            logger.warning("No liquid %s contract for %s at $%.2f — skip.", opt_type, etf, spot)
            continue

        opt_price = contract.get("mid_price") or trader.get_option_price(contract["symbol"])
        if not opt_price or opt_price <= 0:
            logger.warning("No valid price for %s — skip.", contract["symbol"])
            continue

        qty = max(1, int(CAPITAL_PER_ETF // (opt_price * 100)))
        order = trader.buy_option_qty(contract["symbol"], qty)
        if order:
            pos_mgr.open_position(MomentumLeg(
                ticker        = etf,
                direction     = signal.value,
                option_symbol = contract["symbol"],
                qty           = qty,
                entry_price   = opt_price,
            ))

    # Stop-loss sweep over all open legs
    pos_mgr.check_stop_losses(trader)
    logger.info(pos_mgr.summary())


# ── Main ──────────────────────────────────────────────────────────────────

def main(run_once: bool = False):
    logger.info("=" * 65)
    logger.info("Velissaris (2010) Sector Momentum Options Bot  –  paper trading")
    logger.info("=" * 65)

    trader  = AlpacaTrader()
    pos_mgr = MomentumPositionManager()

    acct = trader.get_account()
    if not acct:
        logger.error("Cannot connect to Alpaca. Check API credentials.")
        sys.exit(1)
    logger.info("Account connected. Buying power: $%s", acct.get("buying_power", "N/A"))

    logger.info(
        "Sector ETFs: %s", ", ".join(SECTOR_ETFS)
    )
    logger.info(
        "Capital: $%.0f total / $%.0f per ETF",
        CAPITAL_PER_ETF * len(SECTOR_ETFS), CAPITAL_PER_ETF,
    )

    logger.info("Fetching 1 year of daily closes …")
    prices = fetch_history(SECTOR_ETFS)
    if prices.empty:
        logger.error("Could not fetch price history. Exiting.")
        sys.exit(1)
    logger.info(
        "Price history ready: %d trading days × %d ETFs",
        len(prices), len(prices.columns),
    )

    if run_once:
        run_scan(prices, trader, pos_mgr)
        logger.info("--once mode: exiting.")
        return

    logger.info(
        "Entering momentum loop (polls every %ds). Press Ctrl+C to stop.",
        POLL_INTERVAL_SEC,
    )
    while True:
        try:
            prices = fetch_history(SECTOR_ETFS)   # refresh each cycle
            run_scan(prices, trader, pos_mgr)
            time.sleep(POLL_INTERVAL_SEC)
        except KeyboardInterrupt:
            logger.info("Interrupted by user.")
            break
        except Exception as exc:
            logger.exception("Unhandled error: %s", exc)
            time.sleep(POLL_INTERVAL_SEC)

    logger.info("Closing all open momentum positions …")
    for etf in list(pos_mgr.positions.keys()):
        pos_mgr.close_position(etf, trader)
    logger.info("Momentum bot finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Velissaris (2010) Sector ETF Momentum Options Bot"
    )
    parser.add_argument("--once", action="store_true", help="Run one scan then exit.")
    args = parser.parse_args()
    main(run_once=args.once)
