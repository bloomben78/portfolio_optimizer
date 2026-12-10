"""Inputs for the optimisers: shrunk covariance and shrunk expected returns."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

TRADING_DAYS = 252


def shrunk_covariance(returns: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Annualised Ledoit-Wolf covariance. The sample covariance of 15 assets on 2 years of
    data is noisy, and the optimisers amplify that noise, so it is pulled toward a
    simple target."""
    return LedoitWolf().fit(np.asarray(returns)).covariance_ * TRADING_DAYS


def shrunk_mean(returns: pd.DataFrame | np.ndarray, intensity: float = 0.7) -> np.ndarray:
    """Annualised expected returns, pulled toward the cross-sectional average.

    Sample means are the weakest input in mean-variance optimisation (the standard error
    of a 2-year mean is several times the typical gap between stocks). With ``intensity``
    at 1 every asset gets the same return; at 0 the raw sample mean is used.
    """
    mu = np.asarray(returns).mean(axis=0) * TRADING_DAYS
    return (1 - intensity) * mu + intensity * mu.mean()
