"""
Configuration for Velissaris (2010) Diversified Statistical Arbitrage
— Momentum component: sector ETF EMA crossover.

Runs concurrently with the GGR + OU pairs bot.
Credentials are loaded from .env (current dir, then sibling options_pairs_bot/).
"""

import os
from dotenv import load_dotenv

# Try momentum_bot/.env first, fall back to options_pairs_bot/.env
load_dotenv()
if not os.getenv("ALPACA_API_KEY"):
    _sibling_env = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "../options_pairs_bot/.env",
    )
    load_dotenv(dotenv_path=_sibling_env)

# ── Alpaca credentials (shared with pairs bot) ─────────────────────────────
ALPACA_API_KEY    = os.getenv("ALPACA_API_KEY", "")
ALPACA_API_SECRET = os.getenv("ALPACA_API_SECRET", "")
BASE_URL          = "https://paper-api.alpaca.markets"
DATA_URL          = "https://data.alpaca.markets"

# ── Velissaris (2010) Sector ETFs (Section III) ────────────────────────────
SECTOR_ETFS = ["SPY", "XLF", "XLE", "XLK", "XLP", "XLY", "XLB", "XLI", "XLV", "XLU"]

# ── EMA crossover parameters ───────────────────────────────────────────────
# LONG  if 5-day EMA > 60-day EMA for EMA_CONFIRM_DAYS consecutive days.
# SHORT otherwise (always in market — either call or put).
EMA_SHORT        = 5
EMA_LONG         = 60
EMA_CONFIRM_DAYS = 4    # paper: "previous 4 (or more) trading days"

# ── Capital allocation (50% of $20k total budget → $10k momentum) ──────────
# Each of the 10 sector ETFs gets an equal 5% slice = $1,000.
MOMENTUM_TOTAL_CAPITAL = 10_000
CAPITAL_PER_ETF        = MOMENTUM_TOTAL_CAPITAL / len(SECTOR_ETFS)   # $1,000

# ── Shared variables required by trader.py / options_helper.py ────────────
# (momentum bot inserts its own dir into sys.path first, so these override
#  options_pairs_bot/config.py for any module imported from there)
CAPITAL_PER_LEG   = CAPITAL_PER_ETF     # used by trader.buy_option fallback
MIN_DTE           = 30
OPTION_TYPE_CALL  = "call"
OPTION_TYPE_PUT   = "put"

# ── Risk management ────────────────────────────────────────────────────────
STOP_LOSS_PCT = 0.50    # close if option loses ≥ 50 % of premium

# ── Misc ───────────────────────────────────────────────────────────────────
POLL_INTERVAL_SEC = 300
LOG_FILE          = "momentum_bot.log"
LOG_LEVEL         = "INFO"
POSITIONS_FILE    = "momentum_positions.json"
