"""
GGR + OU-Optimal Pairs Options Trading Bot
===========================================
Combines two academic strategies:

  1. GGR Distance Method (Gatev, Goetzmann & Rouwenhorst 2006 / Krauss 2015)
     ─────────────────────────────────────────────────────────────────────────
     Formation  (12 months): Select top-20 pairs by minimum SSD.
     Trading    (6  months): Monitor normalised spreads, open/close on
                             2σ / 0.5σ thresholds.

  2. OU-Optimal Position Sizing (Guijarro-Ordonez 2019, Theorem 3.2)
     ─────────────────────────────────────────────────────────────────
     Fit an Ornstein-Uhlenbeck process to each pair's formation-period
     spread.  The mean-variance optimal dollar allocation per pair is:

         π*(t) = [a(μ - X_t) - r·p] / (γ·σ²) · e^{r·(T-t)}

     This replaces the fixed $1,000/pair sizing: when a spread has
     diverged far from its long-run mean and reverts quickly (high a),
     the bot bets more; when the edge is marginal, it bets less.

Options logic per signal direction
────────────────────────────────────
  z > +2σ  (A outran B)  →  BUY PUT on A  + BUY CALL on B
  z < −2σ  (B outran A)  →  BUY CALL on A + BUY PUT  on B
  |z| < 0.5σ             →  CLOSE (mean reversion achieved)
  Stop-loss: close if any leg loses ≥ 50% of premium

Usage
─────
  python bot.py          # live trading loop (Ctrl+C to stop)
  python bot.py --once   # formation + one scan pass (testing)
"""

import argparse
import logging
import sys
import time
from datetime import date, timedelta

import pandas as pd
import yfinance as yf

from config import (
    TRADING_MONTHS, POLL_INTERVAL_SEC,
    LOG_LEVEL, LOG_FILE, TOP_N_PAIRS,
)
from formation import FormationEngine, PairStats
from signal_generator import SignalGenerator, Direction, Signal
from options_helper import contracts_for_signal
from position_manager import PositionManager, Leg
from trader import AlpacaTrader

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE),
    ],
)
logger = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _pair_key(pair: PairStats) -> str:
    return f"{pair.ticker_a}_{pair.ticker_b}"


def _fetch_ref_prices(
    pairs: list[PairStats],
    trader: AlpacaTrader,
) -> dict[str, float]:
    """Fetch current prices as the trading-period reference (t0)."""
    tickers = list({p.ticker_a for p in pairs} | {p.ticker_b for p in pairs})
    prices  = trader.get_latest_prices(tickers)

    missing = [t for t in tickers if t not in prices]
    if missing:
        logger.info("Fetching %d missing ref prices via yfinance: %s", len(missing), missing)
        try:
            raw = yf.download(missing, period="5d", auto_adjust=True, progress=False)
            if isinstance(raw.columns, pd.MultiIndex):
                raw = raw["Close"]
            elif "Close" in raw.columns:
                raw = raw["Close"]
            raw.columns = [str(c) for c in raw.columns]
            for t in missing:
                if t in raw.columns:
                    val = raw[t].dropna()
                    if not val.empty:
                        prices[t] = float(val.iloc[-1])
        except Exception as exc:
            logger.warning("yfinance fallback failed: %s", exc)

    still_missing = [t for t in tickers if t not in prices]
    if still_missing:
        logger.warning("Could not get ref prices for: %s", still_missing)

    return prices


# ── Core scan loop ────────────────────────────────────────────────────────────

def run_scan(
    pairs:          list[PairStats],
    ref_prices:     dict[str, float],
    trader:         AlpacaTrader,
    sig_gen:        SignalGenerator,
    pos_mgr:        PositionManager,
    trading_start:  date,
):
    """
    Single scan pass:
      1. Fetch current prices.
      2. Evaluate GGR signal + OU-optimal size for every pair.
      3. Execute OPEN / CLOSE orders.
      4. Check stop-losses.
    """
    tickers    = list({p.ticker_a for p in pairs} | {p.ticker_b for p in pairs})
    cur_prices = trader.get_latest_prices(tickers)
    if not cur_prices:
        logger.warning("Could not fetch current prices – skipping scan.")
        return

    for pair in pairs:
        pk = _pair_key(pair)
        pa = cur_prices.get(pair.ticker_a)
        pb = cur_prices.get(pair.ticker_b)
        if pa is None or pb is None:
            continue

        ref_a = ref_prices.get(pair.ticker_a, pa)
        ref_b = ref_prices.get(pair.ticker_b, pb)

        is_open  = pos_mgr.is_open(pk)
        open_dir = pos_mgr.get_direction(pk)

        signal: Signal = sig_gen.evaluate(
            pair, pa, pb, ref_a, ref_b,
            is_open, open_dir,
            trading_start=trading_start,
        )

        logger.debug(
            "Pair %-12s  z=%+.2f  action=%-5s  spread=%.4f  π*=$%.0f",
            pk, signal.z_score, signal.action, signal.spread, signal.position_size,
        )

        # ── CLOSE ──────────────────────────────────────────────────────────
        if signal.action == "CLOSE":
            logger.info("CLOSE signal for %s  z=%.2f", pk, signal.z_score)
            pos_mgr.close_position(pk, trader)

        # ── OPEN ───────────────────────────────────────────────────────────
        elif signal.action == "OPEN":
            if pos_mgr.open_pair_count() >= TOP_N_PAIRS:
                logger.info("Max positions reached (%d), skip OPEN for %s", TOP_N_PAIRS, pk)
                continue

            leg_capital = signal.position_size / 2   # split evenly: call leg + put leg

            logger.info(
                "OPEN signal for %s  direction=%s  z=%.2f  "
                "π*=$%.0f  (OU half-life=%.1fd)",
                pk, signal.direction.value, signal.z_score,
                signal.position_size,
                pair.ou.half_life_days if pair.ou else float("nan"),
            )

            leg_contracts = contracts_for_signal(signal, cur_prices)
            if len(leg_contracts) < 2:
                logger.warning("Could not find both option contracts for %s, skipping.", pk)
                continue

            executed_legs: list[Leg] = []
            for lc in leg_contracts:
                opt_symbol = lc["contract"]["symbol"]
                opt_price  = lc["contract"].get("mid_price") or trader.get_option_price(opt_symbol)
                if opt_price is None or opt_price <= 0:
                    logger.warning("No option price for %s, skipping leg.", opt_symbol)
                    continue

                # OU-optimal qty: how many contracts fit within leg_capital?
                cost_per_contract = opt_price * 100
                qty = max(1, int(leg_capital // cost_per_contract))

                order = trader.buy_option_qty(opt_symbol, qty, opt_price)
                if order:
                    executed_legs.append(Leg(
                        ticker        = lc["ticker"],
                        option_type   = lc["option_type"],
                        option_symbol = opt_symbol,
                        qty           = qty,
                        entry_price   = opt_price,
                    ))

            if executed_legs:
                pos_mgr.open_position(pk, signal.direction, executed_legs)

    # Stop-loss sweep
    pos_mgr.check_stop_losses(trader)

    logger.info("Scan complete.  %s", pos_mgr.summary())


# ── Main ──────────────────────────────────────────────────────────────────────

def main(run_once: bool = False):
    logger.info("=" * 65)
    logger.info("GGR + OU-Optimal Pairs Options Bot  –  paper trading")
    logger.info("=" * 65)

    trader  = AlpacaTrader()
    pos_mgr = PositionManager()
    sig_gen = SignalGenerator()

    acct = trader.get_account()
    if not acct:
        logger.error("Cannot connect to Alpaca. Check API key / secret in .env")
        sys.exit(1)
    logger.info("Account connected. Buying power: $%s", acct.get("buying_power", "N/A"))

    # ── Formation phase ───────────────────────────────────────────────────
    formation      = FormationEngine()
    pairs          = formation.run()
    trading_start  = date.today()
    trading_end    = trading_start + timedelta(days=TRADING_MONTHS * 30)
    logger.info("Trading period: %s → %s", trading_start, trading_end)

    ref_prices = _fetch_ref_prices(pairs, trader)
    logger.info("Reference prices locked for %d tickers.", len(ref_prices))

    if run_once:
        run_scan(pairs, ref_prices, trader, sig_gen, pos_mgr, trading_start)
        logger.info("--once mode: exiting after single scan.")
        return

    # ── Continuous trading loop ───────────────────────────────────────────
    logger.info(
        "Entering trading loop (polls every %ds). Press Ctrl+C to stop.",
        POLL_INTERVAL_SEC,
    )

    while date.today() <= trading_end:
        try:
            run_scan(pairs, ref_prices, trader, sig_gen, pos_mgr, trading_start)
            time.sleep(POLL_INTERVAL_SEC)
        except KeyboardInterrupt:
            logger.info("Interrupted by user.")
            break
        except Exception as exc:
            logger.exception("Unhandled error in scan: %s", exc)
            time.sleep(POLL_INTERVAL_SEC)

    # ── End of trading period: close all remaining positions ──────────────
    logger.info("Trading period ended. Closing all open positions …")
    for pk in list(pos_mgr.positions.keys()):
        if pos_mgr.is_open(pk):
            pos_mgr.close_position(pk, trader)

    logger.info("Bot finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GGR + OU-Optimal Pairs Options Bot")
    parser.add_argument(
        "--once", action="store_true",
        help="Run formation + one scan pass then exit.",
    )
    args = parser.parse_args()
    main(run_once=args.once)
