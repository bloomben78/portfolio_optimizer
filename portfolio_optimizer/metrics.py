"""Performance and risk statistics of daily return series."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def drawdown(returns: pd.Series) -> pd.Series:
    wealth = (1 + returns).cumprod()
    return wealth / wealth.cummax() - 1


def performance_table(
    returns: pd.DataFrame, rf: float = 0.0, turnover: pd.DataFrame | None = None
) -> pd.DataFrame:
    years = len(returns) / TRADING_DAYS
    # the first rebalance buys the whole portfolio from cash, so it is left out of the turnover average
    rows = {}
    for name, r in returns.items():
        vol = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
        sharpe = (r.mean() * TRADING_DAYS - rf) / vol
        # Lo (2002): standard error of an annualised Sharpe ratio on i.i.d. returns
        sharpe_se = np.sqrt((1 + 0.5 * sharpe**2) / years)
        cutoff = r.quantile(0.05)
        rows[name] = {
            "CAGR": (1 + r).prod() ** (1 / years) - 1,
            "Volatility": vol,
            "Sharpe": sharpe,
            "Sharpe low": sharpe - 1.96 * sharpe_se,
            "Sharpe high": sharpe + 1.96 * sharpe_se,
            "Max drawdown": drawdown(r).min(),
            "VaR 95% (1d)": -cutoff,
            "ES 95% (1d)": -r[r <= cutoff].mean(),
            "Turnover": float(turnover[name].iloc[1:].mean()) if turnover is not None and name in turnover else np.nan,
        }
    return pd.DataFrame(rows).T
