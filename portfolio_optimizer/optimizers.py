"""Long-only portfolio optimisers with a cap on each weight."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def _check(n: int, cap: float) -> None:
    if cap * n < 1 - 1e-9:
        raise ValueError(f"max weight {cap:.0%} is too low for {n} assets (needs at least {1 / n:.1%})")


def _solve(objective, n: int, cap: float, lower: float = 0.0, extra=()) -> np.ndarray:
    start = np.full(n, 1 / n)
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1}, *extra]
    result = minimize(objective, start, method="SLSQP", bounds=[(lower, cap)] * n,
                      constraints=constraints, options={"maxiter": 500, "ftol": 1e-12})
    w = result.x
    ok = result.success and abs(w.sum() - 1) < 1e-6 and (w >= -1e-8).all() and (w <= cap + 1e-8).all()
    # if the solver fails, fall back to equal weights instead of returning garbage
    return np.clip(w, 0, cap) / np.clip(w, 0, cap).sum() if ok else start


def equal_weight(n: int) -> np.ndarray:
    return np.full(n, 1 / n)


def min_variance(cov: np.ndarray, cap: float = 0.25) -> np.ndarray:
    _check(len(cov), cap)
    return _solve(lambda w: w @ cov @ w, len(cov), cap)


def max_sharpe(mu: np.ndarray, cov: np.ndarray, rf: float = 0.0, cap: float = 0.25) -> np.ndarray:
    _check(len(cov), cap)

    def neg_sharpe(w):
        return -(w @ mu - rf) / np.sqrt(w @ cov @ w)

    return _solve(neg_sharpe, len(cov), cap)


def risk_parity(cov: np.ndarray, cap: float = 0.25) -> np.ndarray:
    """Weights such that every asset contributes the same share of portfolio variance."""
    _check(len(cov), cap)
    n = len(cov)

    def objective(w):
        contrib = w * (cov @ w) / (w @ cov @ w)
        return np.sum((contrib - 1 / n) ** 2)

    return _solve(objective, n, cap, lower=1e-6)


def risk_contributions(w: np.ndarray, cov: np.ndarray) -> np.ndarray:
    return w * (cov @ w) / (w @ cov @ w)


def efficient_frontier(mu: np.ndarray, cov: np.ndarray, cap: float = 0.25, points: int = 40):
    """Minimum volatility for a grid of target returns. Returns (volatility, return)."""
    n = len(mu)
    _check(n, cap)

    # highest return reachable under the cap: fill the best assets up to the cap
    best = np.zeros(n)
    left = 1.0
    for i in np.argsort(mu)[::-1]:
        best[i] = min(cap, left)
        left -= best[i]
        if left <= 1e-12:
            break

    low = min_variance(cov, cap) @ mu
    vols, rets = [], []
    for target in np.linspace(low, best @ mu, points):
        match = {"type": "eq", "fun": lambda w, t=target: w @ mu - t}
        w = _solve(lambda w: w @ cov @ w, n, cap, extra=(match,))
        if abs(w @ mu - target) < 1e-4:
            vols.append(float(np.sqrt(w @ cov @ w)))
            rets.append(float(w @ mu))
    return np.array(vols), np.array(rets)
