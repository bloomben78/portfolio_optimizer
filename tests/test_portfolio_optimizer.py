"""Checks on the optimisers and on the absence of look-ahead in the backtest."""

import numpy as np
import pandas as pd

from portfolio_optimizer.backtest import build_strategies, walk_forward
from portfolio_optimizer.estimators import shrunk_covariance
from portfolio_optimizer.optimizers import (
    equal_weight, min_variance, risk_contributions, risk_parity,
)


def make_returns(days: int = 900, assets: int = 8, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    market = rng.normal(0.0004, 0.009, days)
    data = market[:, None] * rng.uniform(0.6, 1.4, assets) + rng.normal(0, 0.008, (days, assets))
    index = pd.bdate_range("2020-01-01", periods=days)
    return pd.DataFrame(data, index=index, columns=[f"S{i}" for i in range(assets)])


def test_weights_are_valid():
    cov = shrunk_covariance(make_returns().iloc[:504])
    for w in (min_variance(cov, 0.3), risk_parity(cov, 0.3)):
        assert abs(w.sum() - 1) < 1e-6
        assert (w >= -1e-8).all() and (w <= 0.3 + 1e-8).all()


def test_min_variance_beats_equal_weight():
    cov = shrunk_covariance(make_returns().iloc[:504])
    w, ew = min_variance(cov, 0.5), equal_weight(len(cov))
    assert w @ cov @ w <= ew @ cov @ ew


def test_risk_parity_equalises_risk_contributions():
    cov = shrunk_covariance(make_returns().iloc[:504])
    contributions = risk_contributions(risk_parity(cov, cap=1.0), cov)
    assert np.allclose(contributions, 1 / len(cov), atol=1e-3)


def test_backtest_does_not_use_the_future():
    returns = make_returns()
    strategies = build_strategies(cap=0.4, rf=0.0, mu_shrink=0.7)
    original = walk_forward(returns, strategies, window=300, step=21, cost_bps=5).returns

    changed = returns.copy()
    changed.iloc[-100:] *= np.random.default_rng(0).normal(1, 3, changed.iloc[-100:].shape)
    altered = walk_forward(changed, strategies, window=300, step=21, cost_bps=5).returns

    cutoff = returns.index[-100]
    before = slice(None, cutoff - pd.Timedelta(days=1))
    assert np.allclose(original.loc[before], altered.loc[before])
    assert not np.allclose(original.loc[cutoff:], altered.loc[cutoff:])
