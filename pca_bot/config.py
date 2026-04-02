"""
Configuration for Guijarro-Ordonez (2019) High-Dimensional PCA
Statistical Arbitrage Bot.

Runs concurrently with the GGR + OU pairs bot.
Credentials are loaded from .env (current dir, then sibling options_pairs_bot/).
"""

import os
from dotenv import load_dotenv

# Try pca_bot/.env first, fall back to options_pairs_bot/.env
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

# ── Universe: 80 liquid large-cap stocks from options_pairs_bot/universe.py ──
# (subset with most active options markets)
UNIVERSE = [
    # Technology
    "AAPL", "MSFT", "GOOGL", "META", "NVDA", "AMD", "CSCO", "ORCL", "IBM",
    # Financials
    "JPM", "BAC", "WFC", "GS", "MS", "C", "AXP", "BLK", "SCHW",
    # Healthcare
    "JNJ", "PFE", "MRK", "ABBV", "LLY", "BMY", "AMGN", "GILD", "UNH",
    # Consumer Discretionary
    "AMZN", "TSLA", "HD", "MCD", "NKE", "SBUX", "TGT", "LOW",
    # Consumer Staples
    "PG", "KO", "PEP", "WMT", "COST",
    # Energy
    "XOM", "CVX", "COP", "SLB", "EOG",
    # Industrials
    "GE", "HON", "CAT", "BA", "UPS", "RTX", "LMT",
]

# ── PCA factor model parameters ────────────────────────────────────────────
N_COMPONENTS  = 5      # number of PCA factors (Guijarro-Ordonez Section 3)
LOOKBACK_DAYS = 252    # 1 year of daily returns for PCA + OU fitting

# ── Signal thresholds (s-score based, no time-based exit) ─────────────────
# Open when |s| exceeds ENTRY_SVALUE; close only when |s| falls below EXIT_SVALUE
ENTRY_SVALUE = 1.25    # open position threshold
EXIT_SVALUE  = 0.75    # close position threshold (mean reversion achieved)
EXIT_SVALUE_ADVERSE_REGIME = 1.10  # tighter exit when macro trend works against position

# ── Risk management ────────────────────────────────────────────────────────
STOP_LOSS_PCT = 0.50   # close if option loses ≥ 50% of premium

# ── OU validity filters ────────────────────────────────────────────────────
MIN_KAPPA      = 0.01  # discard stocks that barely mean-revert (κ < 1% per day)
MAX_SIGMA_EQ   = 3.0   # discard stocks with unrealistically wide equilibrium band

# ── Capital allocation ─────────────────────────────────────────────────────
PCA_TOTAL_CAPITAL = 10_000
MAX_POSITIONS     = 10
CAPITAL_PER_LEG   = PCA_TOTAL_CAPITAL / MAX_POSITIONS  # $1,000 per position

# ── Shared variables required by trader.py / options_helper.py ────────────
MIN_DTE          = 30
OPTION_TYPE_CALL = "call"
OPTION_TYPE_PUT  = "put"

# ── Misc ───────────────────────────────────────────────────────────────────
POLL_INTERVAL_SEC = 300       # 5 minutes between scans
LOG_FILE          = "pca_bot.log"
LOG_LEVEL         = "INFO"
POSITIONS_FILE    = "pca_positions.json"
