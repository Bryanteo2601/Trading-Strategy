"""
Liquid large-cap stock universe used for pair formation.
Drawn from multiple sectors to allow meaningful comovement detection.
"""

# 80 liquid US equities across 8 sectors (~10 per sector)
# A larger universe produces more candidate pairs and better top-20 selection.

UNIVERSE = [
    # Technology
    "AAPL", "MSFT", "GOOGL", "META", "NVDA", "AMD", "INTC", "CSCO", "ORCL", "IBM",
    # Financials
    "JPM",  "BAC",  "WFC",   "GS",   "MS",   "C",   "AXP",  "BLK",  "SCHW", "USB",
    # Healthcare
    "JNJ",  "PFE",  "MRK",   "ABBV", "LLY",  "BMY", "AMGN", "GILD", "CVS",  "UNH",
    # Consumer Discretionary
    "AMZN", "TSLA", "HD",    "MCD",  "NKE",  "SBUX","TGT",  "LOW",  "YUM",  "DRI",
    # Consumer Staples
    "PG",   "KO",   "PEP",   "WMT",  "COST", "CL",  "KMB",  "GIS",  "MKC",  "HSY",
    # Energy
    "XOM",  "CVX",  "COP",   "SLB",  "EOG",  "OXY", "MPC",  "PSX",  "VLO",  "HAL",
    # Industrials
    "GE",   "HON",  "CAT",   "BA",   "UPS",  "FDX", "RTX",  "DE",   "MMM",  "LMT",
    # Utilities / REITs
    "NEE",  "DUK",  "SO",    "D",    "AEP",  "EXC", "SRE",  "PCG",  "AWK",  "WEC",
]
