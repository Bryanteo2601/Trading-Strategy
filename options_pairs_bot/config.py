"""
Central configuration for the GGR Pairs Options Trading Bot.
Strategy based on Krauss (2015): Statistical Arbitrage Pairs Trading Strategies.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── Alpaca credentials ──────────────────────────────────────────────────────
ALPACA_API_KEY    = os.getenv("ALPACA_API_KEY", "")
ALPACA_API_SECRET = os.getenv("ALPACA_API_SECRET", "")
BASE_URL          = "https://paper-api.alpaca.markets"
DATA_URL          = "https://data.alpaca.markets"

# ── GGR pairs-formation parameters (Gatev, Goetzmann & Rouwenhorst 2006) ───
FORMATION_MONTHS  = 12      # Look-back window to compute SSD and select pairs
TRADING_MONTHS    = 6       # Forward window to actively trade selected pairs
TOP_N_PAIRS       = 20      # Top-N pairs ranked by minimum SSD

# ── Signal thresholds ────────────────────────────────────────────────────────
ENTRY_SIGMA       = 2.0     # Open a trade when |spread| > ENTRY_SIGMA * σ
EXIT_SIGMA        = 0.5     # Close a trade when |spread| < EXIT_SIGMA * σ
STOP_LOSS_PCT     = 0.50    # Close if option position loses 50 % of premium

# ── Position sizing ──────────────────────────────────────────────────────────
MAX_TOTAL_CAPITAL = 20_000          # Hard cap across all open positions  ($)
CAPITAL_PER_PAIR  = MAX_TOTAL_CAPITAL / TOP_N_PAIRS   # $1 000 per pair
CAPITAL_PER_LEG   = CAPITAL_PER_PAIR / 2              # $500  per call/put leg

# ── Options selection ────────────────────────────────────────────────────────
MIN_DTE           = 30      # Minimum days-to-expiry when entering
TARGET_DTE        = 45      # Preferred days-to-expiry (closest monthly)
OPTION_TYPE_CALL  = "call"
OPTION_TYPE_PUT   = "put"

# ── Polling interval ─────────────────────────────────────────────────────────
POLL_INTERVAL_SEC = 300     # Re-check signals every 5 minutes during market hours

# ── OU / Stochastic-control parameters (Guijarro-Ordonez 2019) ──────────────
#   Mean-variance optimal position:
#     π*(t) = [a(μ - X_t) - r·p] / (γ·σ²) · e^{r·(T-t)}
#
RISK_AVERSION     = 2.0     # γ — higher → smaller positions
RISK_FREE_RATE    = 0.05    # r — annualised (5 % ≈ current Fed funds)
OU_MIN_HALF_LIFE  = 2       # discard pairs whose spread half-life < 2 days
OU_MAX_HALF_LIFE  = 90      # discard pairs whose spread half-life > 90 days

# ── Logging ──────────────────────────────────────────────────────────────────
LOG_LEVEL         = "INFO"
LOG_FILE          = "bot.log"
