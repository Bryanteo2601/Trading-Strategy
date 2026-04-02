"""
Ornstein-Uhlenbeck Parameter Estimator
=======================================
Fits a 1-D OU process to a pair's normalised spread series using
ordinary least-squares on the discrete-time AR(1) representation.

Model (continuous time):
    dX_t = a (μ - X_t) dt + σ dB_t

Discrete-time equivalent (Euler, dt = 1 trading day):
    X_{t+1} = X_t + a(μ - X_t)·Δt + ε_t
            = (1 - a·Δt) X_t + a·μ·Δt + ε_t
            ≡ φ · X_t  + c  + ε_t

OLS gives φ and c → recover  a = (1 - φ) / Δt,  μ = c / (a·Δt).

Reference: Guijarro-Ordonez (2019), Assumption 3 & Section 5.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class OUParams:
    """Estimated parameters of dX = a(μ - X)dt + σ dB."""
    a:     float   # mean-reversion speed  (> 0 → stationary)
    mu:    float   # long-run mean
    sigma: float   # diffusion coefficient (σ of daily increments)
    half_life_days: float  # ln(2) / a  expressed in trading days


def fit_ou(spread: pd.Series, dt: float = 1.0) -> OUParams:
    """
    Fit OU parameters from a daily spread series via OLS.

    Parameters
    ----------
    spread : pd.Series
        Normalised spread  X_t = P_a(t)/P_a(t0) - P_b(t)/P_b(t0)
    dt     : float
        Time step in trading days (default 1).

    Returns
    -------
    OUParams
    """
    x   = spread.values[:-1]
    x1  = spread.values[1:]

    # OLS: x1 = phi * x + c + eps
    # Design matrix [x, 1]
    A   = np.column_stack([x, np.ones(len(x))])
    result = np.linalg.lstsq(A, x1, rcond=None)
    phi, c = result[0]

    # Residual std → σ
    residuals = x1 - (phi * x + c)
    sigma_daily = float(np.std(residuals, ddof=2))

    # Recover continuous-time parameters
    # phi = 1 - a*dt  →  a = (1 - phi) / dt
    a = max((1.0 - phi) / dt, 1e-6)   # clamp to positive
    mu = c / (a * dt)
    half_life = np.log(2) / a          # in trading days

    return OUParams(a=a, mu=mu, sigma=sigma_daily, half_life_days=half_life)
