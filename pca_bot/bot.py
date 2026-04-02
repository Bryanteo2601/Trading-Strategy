"""
Improved Guijarro-Ordonez (2019) PCA Statistical Arbitrage Options Bot
======================================================================
Execution-aware, filter-driven version of the PCA stat-arb options bot.

Usage
──────
  cd pca_bot
  python bot.py           # continuous polling loop (Ctrl+C to stop)
  python bot.py --once    # single scan then exit (testing)
"""

import argparse
import logging
import os
import sys
import time
from dataclasses import dataclass
from datetime import time as dtime

import pandas as pd
import yfinance as yf

_PAIRS_BOT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "../options_pairs_bot",
)
sys.path.insert(1, _PAIRS_BOT_DIR)

from trader import AlpacaTrader            # noqa: E402
from options_helper import find_contract   # noqa: E402

from config import (                       # noqa: E402
    UNIVERSE, CAPITAL_PER_LEG, MAX_POSITIONS,
    ENTRY_SVALUE, EXIT_SVALUE,
    POLL_INTERVAL_SEC, LOG_FILE, LOG_LEVEL, POSITIONS_FILE,
)
from pca_factor_model import compute_s_scores, StockSignal   # noqa: E402
from position_manager import PCAPositionManager, PCALeg      # noqa: E402

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE),
    ],
)
logger = logging.getLogger(__name__)

# ===========================
# Institutional-style params
# ===========================
MARKET_TZ = "America/New_York"
TRADE_START = dtime(10, 0)
TRADE_END = dtime(16, 0)
MAX_SPREAD_PCT = 0.12
MID_SPREAD_PCT = 0.07
TIGHT_SPREAD_PCT = 0.04
VOL_SPIKE_RET_PCT = 0.02
REGIME_TREND_THRESHOLD = 0.015   # 20d SPY absolute return threshold
REGIME_VOL_THRESHOLD = 0.025     # 20d SPY realized daily vol threshold
CONFIRM_BARS = 2
ENTRY_BUFFER = 0.10              # require stronger signal than raw entry
USE_LIMIT_ORDERS = True
MAX_FILL_ATTEMPTS = 3
FILL_WAIT_SEC = 2
ENABLE_MARKET_REGIME_FILTER = True
ENABLE_INTRADAY_CONFIRMATION = True


@dataclass
class SignalState:
    last_s_score: float | None = None
    above_entry_count: int = 0


_signal_state: dict[str, SignalState] = {}


def fetch_history(tickers: list[str], trader: AlpacaTrader) -> pd.DataFrame:
    """
    Fetch 1 year of daily closing prices, then patch the latest row with
    live Alpaca prices so s-scores update intraday.
    """
    try:
        raw = yf.download(tickers, period="1y", auto_adjust=True, progress=False)
        if isinstance(raw.columns, pd.MultiIndex):
            prices = raw["Close"]
        elif "Close" in raw.columns:
            prices = raw[["Close"]].rename(columns={"Close": tickers[0]})
        else:
            prices = raw
        prices.columns = [str(c) for c in prices.columns]
        prices = prices.dropna(how="all")
    except Exception as exc:
        logger.error("Failed to fetch price history: %s", exc)
        return pd.DataFrame()

    try:
        live = trader.get_latest_prices(tickers)
        if live:
            today = pd.Timestamp.now(tz=MARKET_TZ).normalize().tz_localize(None)
            for ticker, price in live.items():
                if ticker in prices.columns:
                    prices.loc[today, ticker] = price
            prices = prices.sort_index()
    except Exception as exc:
        logger.warning("Could not patch live prices: %s", exc)

    return prices


def is_good_time() -> bool:
    now = pd.Timestamp.now(tz=MARKET_TZ).time()
    return TRADE_START <= now <= TRADE_END


def compute_market_regime(prices: pd.DataFrame) -> dict:
    """Simple regime filter from SPY or fallback broad universe average."""
    if "SPY" in prices.columns:
        base = prices["SPY"].dropna()
    else:
        base = prices.mean(axis=1).dropna()

    rets = base.pct_change().dropna()
    if len(rets) < 20:
        return {"allow_mean_reversion": True, "reason": "insufficient history"}

    trend_20d = float(base.iloc[-1] / base.iloc[-20] - 1)
    vol_20d = float(rets.iloc[-20:].std())
    trending = abs(trend_20d) >= REGIME_TREND_THRESHOLD
    too_volatile = vol_20d >= REGIME_VOL_THRESHOLD

    return {
        "allow_mean_reversion": not (trending or too_volatile),
        "trend_20d": trend_20d,
        "vol_20d": vol_20d,
        "trending": trending,
        "too_volatile": too_volatile,
    }


def passes_intraday_volatility_filter(prices: pd.DataFrame, ticker: str, spot: float) -> bool:
    """Proxy for shock filtering when no external news feed is wired in."""
    if ticker not in prices.columns:
        return True
    series = prices[ticker].dropna()
    if len(series) < 2:
        return True
    prev = float(series.iloc[-2])
    if prev <= 0:
        return True
    jump = abs(spot / prev - 1)
    return jump < VOL_SPIKE_RET_PCT


def update_confirmation(sig: StockSignal) -> tuple[bool, str]:
    state = _signal_state.setdefault(sig.ticker, SignalState())
    threshold = ENTRY_SVALUE + ENTRY_BUFFER
    abs_s = abs(sig.s_score)

    if abs_s >= threshold:
        if state.last_s_score is not None and abs(state.last_s_score) >= threshold:
            state.above_entry_count += 1
        else:
            state.above_entry_count = 1
    else:
        state.above_entry_count = 0

    state.last_s_score = sig.s_score

    if not ENABLE_INTRADAY_CONFIRMATION:
        return abs_s >= threshold, "confirmation disabled"

    ok = state.above_entry_count >= CONFIRM_BARS
    return ok, f"confirm_count={state.above_entry_count}/{CONFIRM_BARS}"


def multi_alpha_score(sig: StockSignal, prices: pd.DataFrame, ticker: str) -> tuple[float, dict]:
    """
    Combine OU/PCA with two lightweight overlays:
    1) 5d reversal alpha
    2) z-scored distance from 20d moving average
    """
    close = prices[ticker].dropna()
    if len(close) < 21:
        return abs(sig.s_score), {"ou_component": abs(sig.s_score), "rev5": 0.0, "ma20_z": 0.0}

    ret5 = float(close.iloc[-1] / close.iloc[-6] - 1) if len(close) >= 6 else 0.0
    ma20 = float(close.iloc[-20:].mean())
    std20 = float(close.iloc[-20:].std()) or 1.0
    ma20_z = (float(close.iloc[-1]) - ma20) / std20

    signed_ou = sig.s_score
    signed_rev = ret5 * 10.0
    signed_ma = ma20_z

    if signed_ou > 0:   # bot wants PUT / short underlying direction
        alignment = 0.5 * max(0.0, signed_rev) + 0.5 * max(0.0, signed_ma)
    else:               # bot wants CALL / long underlying direction
        alignment = 0.5 * max(0.0, -signed_rev) + 0.5 * max(0.0, -signed_ma)

    combo = 0.70 * abs(signed_ou) + 0.30 * alignment
    return combo, {
        "ou_component": round(abs(signed_ou), 4),
        "rev5": round(ret5, 4),
        "ma20_z": round(ma20_z, 4),
        "combo": round(combo, 4),
    }


def choose_limit_price_for_buy(contract: dict) -> float | None:
    bid = contract.get("bid")
    ask = contract.get("ask")
    if not bid or not ask or ask <= bid:
        return None
    mid = (bid + ask) / 2.0
    spread = ask - bid
    spread_pct = spread / mid if mid > 0 else 999

    if spread_pct > MAX_SPREAD_PCT:
        return None
    if spread_pct <= TIGHT_SPREAD_PCT:
        return round(mid, 2)
    if spread_pct <= MID_SPREAD_PCT:
        return round(mid + 0.25 * spread, 2)
    return round(mid + 0.50 * spread, 2)


def place_entry_order(trader: AlpacaTrader, symbol: str, qty: int, contract: dict) -> tuple[object, str]:
    """
    Try increasingly aggressive limit prices.
    Falls back to market if the trader implementation lacks limit support.
    """
    bid = contract.get("bid")
    ask = contract.get("ask")
    mid = contract.get("mid_price")

    if not USE_LIMIT_ORDERS or not bid or not ask or ask <= bid:
        opt_price = mid or trader.get_option_price(symbol)
        if not opt_price or opt_price <= 0:
            return None, "no valid fallback price"
        return trader.buy_option_qty(symbol, qty, opt_price), f"market_fallback@{opt_price}"

    spread = ask - bid
    price_ladder = []
    if mid:
        price_ladder.append(round(mid, 2))
    price_ladder.extend([
        round(bid + 0.25 * spread, 2),
        round(bid + 0.50 * spread, 2),
        round(bid + 0.75 * spread, 2),
    ])
    price_ladder = sorted(set(p for p in price_ladder if bid <= p <= ask))

    if hasattr(trader, "buy_option_limit"):
        for i, px in enumerate(price_ladder[:MAX_FILL_ATTEMPTS], start=1):
            order = trader.buy_option_limit(symbol, qty, px)
            if order:
                return order, f"limit_fill_attempt={i}@{px}"
            time.sleep(FILL_WAIT_SEC)
        return None, "limit_attempts_failed"

    fallback_price = price_ladder[min(len(price_ladder)-1, 1)] if price_ladder else (mid or ask)
    order = trader.buy_option_qty(symbol, qty, fallback_price)
    return order, f"market_adapter_used@{fallback_price}"


def run_scan(prices: pd.DataFrame, trader: AlpacaTrader, pos_mgr: PCAPositionManager):
    signals: list[StockSignal] = compute_s_scores(prices)
    if not signals:
        logger.warning("No valid s-scores computed — skipping scan.")
        return

    s_map = {sig.ticker: sig.s_score for sig in signals}
    regime = compute_market_regime(prices)
    pos_mgr.check_exits(s_map, trader, regime=regime)
    pos_mgr.check_stop_losses(trader)

    if not is_good_time():
        logger.info("Execution filter: outside trading window %s-%s", TRADE_START, TRADE_END)
        logger.info(pos_mgr.summary())
        return
    if ENABLE_MARKET_REGIME_FILTER and not regime.get("allow_mean_reversion", True):
        logger.info(
            "Execution filter: regime blocked mean-reversion | trend_20d=%.2f%% vol_20d=%.2f%%",
            100 * regime.get("trend_20d", 0.0),
            100 * regime.get("vol_20d", 0.0),
        )
        logger.info(pos_mgr.summary())
        return

    live_tickers = [sig.ticker for sig in signals]
    spot_prices = trader.get_latest_prices(live_tickers)

    ranked_candidates = []
    for sig in signals:
        combo, diagnostics = multi_alpha_score(sig, prices, sig.ticker)
        ranked_candidates.append((sig, combo, diagnostics))
    ranked_candidates.sort(key=lambda x: x[1], reverse=True)

    for sig, combo, diagnostics in ranked_candidates:
        if pos_mgr.open_count() >= MAX_POSITIONS:
            break
        if pos_mgr.is_open(sig.ticker):
            continue
        if abs(sig.s_score) < ENTRY_SVALUE + ENTRY_BUFFER:
            break

        confirmed, confirm_reason = update_confirmation(sig)
        if not confirmed:
            logger.info("Skip %-5s: %s | s=%.2f", sig.ticker, confirm_reason, sig.s_score)
            continue

        spot = spot_prices.get(sig.ticker)
        if not spot or spot <= 0:
            logger.warning("No spot price for %s, skipping.", sig.ticker)
            continue

        if not passes_intraday_volatility_filter(prices, sig.ticker, spot):
            logger.info("Skip %-5s: volatility-shock proxy triggered", sig.ticker)
            continue

        if sig.s_score > 0:
            opt_type = "put"
            direction = "SHORT"
        else:
            opt_type = "call"
            direction = "LONG"

        contract = find_contract(sig.ticker, opt_type, spot)
        if not contract:
            logger.warning("No liquid %s contract for %s at $%.2f", opt_type, sig.ticker, spot)
            continue

        limit_px = choose_limit_price_for_buy(contract)
        if USE_LIMIT_ORDERS and limit_px is None:
            logger.info("Skip %-5s: spread too wide or invalid quote for %s", sig.ticker, contract.get("symbol"))
            continue

        ref_price = limit_px or contract.get("mid_price") or trader.get_option_price(contract["symbol"])
        if not ref_price or ref_price <= 0:
            logger.warning("No valid price for %s — skip.", contract["symbol"])
            continue

        # Stage into position with a half-size first clip.
        full_qty = max(1, int(CAPITAL_PER_LEG // (ref_price * 100)))
        qty = max(1, int(round(full_qty * 0.5)))

        order, exec_reason = place_entry_order(trader, contract["symbol"], qty, contract)
        if order:
            pos_mgr.open_position(PCALeg(
                ticker=sig.ticker,
                direction=direction,
                option_symbol=contract["symbol"],
                qty=qty,
                entry_price=ref_price,
                entry_s_score=sig.s_score,
            ))
            logger.info(
                "ENTRY  %-5s combo=%.2f ou=%.2f rev5=%s ma20_z=%s via=%s",
                sig.ticker,
                combo,
                diagnostics.get("ou_component"),
                diagnostics.get("rev5"),
                diagnostics.get("ma20_z"),
                exec_reason,
            )

    logger.info(pos_mgr.summary())
    logger.info(
        "Top 5 ranked signals: %s",
        "  ".join(
            f"{sig.ticker}=combo{combo:.2f}/s{sig.s_score:+.2f}"
            for sig, combo, _ in ranked_candidates[:5]
        ),
    )


def main(run_once: bool = False):
    logger.info("=" * 72)
    logger.info("Improved PCA Stat Arb Options Bot — execution-aware paper trading")
    logger.info("=" * 72)

    trader = AlpacaTrader()
    pos_mgr = PCAPositionManager()

    acct = trader.get_account()
    if not acct:
        logger.error("Cannot connect to Alpaca. Check API credentials.")
        sys.exit(1)
    logger.info("Account connected. Buying power: $%s", acct.get("buying_power", "N/A"))

    logger.info("Universe: %d stocks | max %d positions | $%.0f/position", len(UNIVERSE), MAX_POSITIONS, CAPITAL_PER_LEG)
    logger.info("Signal thresholds: entry |s| > %.2f (+ buffer %.2f) exit |s| < %.2f", ENTRY_SVALUE, ENTRY_BUFFER, EXIT_SVALUE)
    logger.info("Execution filters: time=%s-%s max_spread=%.1f%% confirm=%d regime=%s",
                TRADE_START, TRADE_END, 100 * MAX_SPREAD_PCT, CONFIRM_BARS, ENABLE_MARKET_REGIME_FILTER)

    prices = fetch_history(UNIVERSE, trader)
    if prices.empty:
        logger.error("Could not fetch price history. Exiting.")
        sys.exit(1)

    if run_once:
        run_scan(prices, trader, pos_mgr)
        logger.info("--once mode: exiting.")
        return

    logger.info("Entering scan loop (%ds). Press Ctrl+C to stop.", POLL_INTERVAL_SEC)
    while True:
        try:
            prices = fetch_history(UNIVERSE, trader)
            run_scan(prices, trader, pos_mgr)
            time.sleep(POLL_INTERVAL_SEC)
        except KeyboardInterrupt:
            logger.info("Interrupted by user.")
            break
        except Exception as exc:
            logger.exception("Unhandled error: %s", exc)
            time.sleep(POLL_INTERVAL_SEC)

    logger.info("Bot stopped. Positions persisted to %s.", POSITIONS_FILE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Improved PCA statistical arbitrage options bot")
    parser.add_argument("--once", action="store_true", help="Run one scan then exit.")
    args = parser.parse_args()
    main(run_once=args.once)
