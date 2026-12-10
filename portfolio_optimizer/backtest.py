"""Walk-forward backtest: weights at each rebalance use only data available before that day."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from portfolio_optimizer.estimators import shrunk_covariance, shrunk_mean
from portfolio_optimizer.optimizers import equal_weight, max_sharpe, min_variance, risk_parity

# a strategy turns the estimation-window returns into target weights
Strategy = Callable[[np.ndarray], np.ndarray]


def build_strategies(cap: float, rf: float, mu_shrink: float) -> dict[str, Strategy]:
    return {
        "Equal weight": lambda r: equal_weight(r.shape[1]),
        "Min variance": lambda r: min_variance(shrunk_covariance(r), cap),
        "Risk parity": lambda r: risk_parity(shrunk_covariance(r), cap),
        "Max Sharpe": lambda r: max_sharpe(shrunk_mean(r, mu_shrink), shrunk_covariance(r), rf, cap),
    }


@dataclass
class BacktestResult:
    returns: pd.DataFrame               # net daily returns, one column per strategy
    weights: dict[str, pd.DataFrame]    # target weights chosen at each rebalance date
    turnover: pd.DataFrame              # one-way turnover at each rebalance date


def walk_forward(
    returns: pd.DataFrame,
    strategies: dict[str, Strategy],
    window: int = 504,
    step: int = 21,
    cost_bps: float = 5.0,
) -> BacktestResult:
    """Rebalance every ``step`` days on the last ``window`` days of returns.

    Between rebalances the weights drift with prices. Each rebalance pays
    ``cost_bps`` per unit of turnover. The first allocation is bought from cash.
    """
    if len(returns) <= window + step:
        raise ValueError(f"need more than {window + step} daily returns, got {len(returns)}")

    values = returns.to_numpy()
    n_days, n_assets = values.shape
    dates = returns.index[window:]
    rebalance_days = set(range(window, n_days, step))

    net = {name: np.zeros(n_days - window) for name in strategies}
    chosen = {name: {} for name in strategies}
    traded = {name: {} for name in strategies}

    for name, strategy in strategies.items():
        held = np.zeros(n_assets)
        for t in range(window, n_days):
            cost = 0.0
            if t in rebalance_days:
                target = strategy(values[t - window:t])
                turnover = float(np.abs(target - held).sum())
                cost = turnover * cost_bps / 1e4
                held = target
                chosen[name][returns.index[t]] = target
                traded[name][returns.index[t]] = turnover
            gross = float(held @ values[t])
            net[name][t - window] = gross - cost
            held = held * (1 + values[t]) / (1 + gross)

    return BacktestResult(
        returns=pd.DataFrame(net, index=dates),
        weights={n: pd.DataFrame(chosen[n], index=returns.columns).T for n in strategies},
        turnover=pd.DataFrame(traded),
    )
