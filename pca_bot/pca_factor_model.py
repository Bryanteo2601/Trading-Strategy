"""
Guijarro-Ordonez (2019) PCA Factor Model + OU S-Score
======================================================
Section 3 of the paper:

  dR_t = Λ · dF_t + dX_t

  where:
    R_t = vector of stock returns
    F_t = K-dimensional PCA factor process
    Λ   = (N×K) factor loading matrix
    X_t = idiosyncratic residual (modelled as OU)

For each stock i, the cumulative idiosyncratic residual X_i(t) is fit
to an OU process:  dX_i = a_i(μ_i − X_i)dt + σ_i dW_i

S-score (eq. in Section 3.2):
    s_i = (X_i − μ_i) / σ_eq,i     where  σ_eq,i = σ_i / √(2·a_i)

Trading rule (signal-based only — no time-based exit):
    s_i >  ENTRY_SVALUE  →  BUY PUT  (stock expected to revert DOWN)
    s_i < -ENTRY_SVALUE  →  BUY CALL (stock expected to revert UP)
    |s_i| <  EXIT_SVALUE →  CLOSE position
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from config import N_COMPONENTS, MIN_KAPPA, MAX_SIGMA_EQ

logger = logging.getLogger(__name__)


@dataclass
class OUParams:
    """Fitted OU parameters for one stock."""
    kappa:    float   # mean-reversion speed (per day)
    mu:       float   # long-run mean of cumulative residual
    sigma:    float   # vol of OU innovations
    sigma_eq: float   # equilibrium std = sigma / sqrt(2*kappa)


@dataclass
class StockSignal:
    ticker:   str
    s_score:  float
    ou:       OUParams
    x_latest: float   # latest cumulative residual value


def _fit_ou(x: np.ndarray) -> Optional[OUParams]:
    """
    Fit OU to cumulative residual series x via discrete AR(1) OLS.

    ΔX = α + β·X_{t-1} + ε   →   κ = -β,  μ = -α/β
    """
    if len(x) < 30:
        return None

    dx    = np.diff(x)
    x_lag = x[:-1]

    A = np.column_stack([np.ones(len(x_lag)), x_lag])
    try:
        coeffs, _, _, _ = np.linalg.lstsq(A, dx, rcond=None)
    except Exception:
        return None

    alpha, beta = coeffs
    kappa = -beta

    if kappa <= MIN_KAPPA:
        return None   # not mean-reverting

    mu       = -alpha / beta
    residuals = dx - (alpha + beta * x_lag)
    sigma     = float(np.std(residuals))
    sigma_eq  = sigma / np.sqrt(2.0 * kappa)

    if sigma_eq > MAX_SIGMA_EQ or sigma_eq <= 0:
        return None

    return OUParams(kappa=kappa, mu=mu, sigma=sigma, sigma_eq=sigma_eq)


def compute_s_scores(prices: pd.DataFrame) -> list[StockSignal]:
    """
    Main entry point.

    Parameters
    ----------
    prices : pd.DataFrame
        Daily closing prices, shape (T, N).
        Columns = ticker names.  Must contain at least N_COMPONENTS+30 rows.

    Returns
    -------
    list[StockSignal]
        One entry per tradable stock (those with valid OU fit).
    """
    prices = prices.dropna(how="all").ffill().dropna(axis=1)

    if len(prices) < N_COMPONENTS + 30 or len(prices.columns) < N_COMPONENTS + 1:
        logger.warning("Insufficient data for PCA: %d rows, %d cols", len(prices), len(prices.columns))
        return []

    # ── Step 1: Daily returns ──────────────────────────────────────────────
    returns = prices.pct_change().dropna()   # shape (T-1, N)

    # ── Step 2: Standardize returns (zero mean, unit variance) ────────────
    mu_r  = returns.mean()
    std_r = returns.std().replace(0, 1)
    R_std = (returns - mu_r) / std_r         # standardized returns

    # ── Step 3: PCA – extract K common factors ────────────────────────────
    pca = PCA(n_components=N_COMPONENTS)
    pca.fit(R_std.values)

    # Factor scores: F(t) = R_std · V   shape (T-1, K)
    F = R_std.values @ pca.components_.T     # (T-1, K)

    # Factor loadings Λ: shape (N, K)
    Lambda = pca.components_.T               # (N, K)

    # ── Step 4: Idiosyncratic residuals ε_i(t) = R_i(t) − Λ_i · F(t) ────
    fitted   = F @ Lambda.T                  # (T-1, N)
    epsilon  = R_std.values - fitted         # (T-1, N)  — idiosyncratic daily shocks

    # ── Step 5: Cumulative residuals X_i(t) = Σ ε_i(s)  s=1..t ──────────
    X = np.cumsum(epsilon, axis=0)           # (T-1, N)

    tickers = list(R_std.columns)
    signals: list[StockSignal] = []

    for j, ticker in enumerate(tickers):
        x_series = X[:, j]
        ou = _fit_ou(x_series)
        if ou is None:
            continue

        x_latest = float(x_series[-1])
        s_score  = (x_latest - ou.mu) / ou.sigma_eq

        signals.append(StockSignal(
            ticker   = ticker,
            s_score  = s_score,
            ou       = ou,
            x_latest = x_latest,
        ))

    logger.info(
        "PCA model: %d stocks fitted, %d with valid OU parameters",
        len(tickers), len(signals),
    )
    return signals
