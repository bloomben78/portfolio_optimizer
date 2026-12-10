"""Four charts: equity curves, drawdowns, latest weights and the efficient frontier."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from portfolio_optimizer.metrics import drawdown  # noqa: E402

SURFACE, INK, INK_SECONDARY, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
PALETTE = ["#2a78d6", "#eb6834", "#2f9e6b", "#8a5cd0", "#e34948"]

STYLE = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
    "axes.labelcolor": INK_SECONDARY, "axes.titlecolor": INK, "axes.titlesize": 14,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY,
    "legend.frameon": False, "legend.fontsize": 9.5, "font.size": 10.5,
}


def _colors(columns, benchmark: str | None) -> dict[str, str]:
    strategies = [c for c in columns if c != benchmark]
    colors = {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(strategies)}
    if benchmark in columns:
        colors[benchmark] = INK
    return colors


def _save(fig, output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)
    return output


def save_equity_chart(returns: pd.DataFrame, output: Path, benchmark: str | None) -> Path:
    colors = _colors(returns.columns, benchmark)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11, 6), dpi=110)
        for name in returns:
            wealth = 100 * (1 + returns[name]).cumprod()
            ax.plot(wealth.index, wealth, color=colors[name], linewidth=1.4 if name != benchmark else 1.6,
                    linestyle="--" if name == benchmark else "-", label=name)
        ax.set_title("Out-of-sample growth of 100 (net of costs)")
        ax.set_ylabel("Portfolio value")
        ax.legend(loc="upper left", ncols=2)
        fig.tight_layout()
    return _save(fig, output)


def save_drawdown_chart(returns: pd.DataFrame, output: Path, benchmark: str | None) -> Path:
    colors = _colors(returns.columns, benchmark)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11, 5), dpi=110)
        for name in returns:
            dd = drawdown(returns[name])
            ax.plot(dd.index, dd, color=colors[name], linewidth=1.1,
                    linestyle="--" if name == benchmark else "-", label=f"{name} ({dd.min():.0%})")
        ax.set_title("Drawdown from previous peak (worst in brackets)")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.legend(loc="lower left", ncols=2)
        fig.tight_layout()
    return _save(fig, output)


def save_weights_chart(latest: pd.DataFrame, output: Path) -> Path:
    """``latest``: rows = strategies, columns = tickers, values = latest target weights."""
    colors = _colors(latest.index, None)
    n = len(latest)
    x = np.arange(latest.shape[1])
    width = 0.8 / n
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11, 5.5), dpi=110)
        for i, (name, row) in enumerate(latest.iterrows()):
            ax.bar(x + (i - (n - 1) / 2) * width, row.to_numpy(), width=width,
                   color=colors[name], label=name)
        ax.set_xticks(x, latest.columns, rotation=0)
        ax.set_title("Target weights today")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.legend(loc="upper right", ncols=2)
        fig.tight_layout()
    return _save(fig, output)


def save_frontier_chart(
    tickers: list[str],
    mu: np.ndarray,
    cov: np.ndarray,
    frontier: tuple[np.ndarray, np.ndarray],
    latest: pd.DataFrame,
    output: Path,
) -> Path:
    colors = _colors(latest.index, None)
    vols, rets = frontier
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(10, 6.5), dpi=110)
        ax.plot(vols, rets, color=INK, linewidth=2, label="Efficient frontier (capped, long-only)")
        asset_vol = np.sqrt(np.diag(cov))
        ax.scatter(asset_vol, mu, color=INK_SECONDARY, s=22, zorder=3)
        for t, v, m in zip(tickers, asset_vol, mu):
            ax.annotate(t, (v, m), xytext=(4, 3), textcoords="offset points", fontsize=8.5,
                        color=INK_SECONDARY)
        for name, row in latest.iterrows():
            w = row.to_numpy()
            ax.scatter(np.sqrt(w @ cov @ w), w @ mu, s=90, color=colors[name], edgecolor="white",
                       zorder=4, label=name)
        ax.set_title("Efficient frontier on the latest estimation window")
        ax.set_xlabel("Volatility (annualised)")
        ax.set_ylabel("Expected return (shrunk, annualised)")
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.legend(loc="lower right")
        fig.tight_layout()
    return _save(fig, output)
