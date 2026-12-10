"""Short Markdown report: setup and three tables (performance, risk, weights)."""

from __future__ import annotations

import pandas as pd


def _pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def _best(perf: pd.DataFrame, benchmark: str | None, column: str, highest: bool) -> str:
    """Name of the best strategy for a column (the benchmark is never highlighted)."""
    values = perf.drop(index=benchmark, errors="ignore")[column].dropna()
    return values.idxmax() if highest else values.idxmin()


def _table(perf: pd.DataFrame, benchmark: str | None, columns: list) -> list[str]:
    """``columns``: (header, key, formatter, highest_is_best or None for no highlight)."""
    lines = ["| Strategy | " + " | ".join(c[0] for c in columns) + " |",
             "|---|" + "---:|" * len(columns)]
    winners = {c[1]: _best(perf, benchmark, c[1], c[3]) for c in columns if c[3] is not None}
    for name, row in perf.iterrows():
        cells = []
        for _, key, fmt, _ in columns:
            text = "n/a" if pd.isna(row[key]) else fmt(row[key])
            cells.append(f"**{text}**" if winners.get(key) == name else text)
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def build_report(
    perf: pd.DataFrame,
    benchmark: str | None,
    start: pd.Timestamp,
    end: pd.Timestamp,
    n_assets: int,
    window: int,
    step: int,
    cap: float,
    cost_bps: float,
    rf: float,
    mu_shrink: float,
    latest: pd.DataFrame,
) -> str:
    years = (end - start).days / 365.25
    out: list[str] = []
    add = out.append

    add("# Portfolio optimisation: walk-forward backtest\n")
    add(f"**Out-of-sample:** {start:%Y-%m-%d} to {end:%Y-%m-%d} ({years:.1f} years)  ")
    add(f"**Universe:** {n_assets} stocks, long-only, max weight {cap:.0%}  ")
    add(f"**Estimation:** previous {window} days, rebalanced every {step} days, "
        f"expected returns shrunk {mu_shrink:.0%} toward their average  ")
    add(f"**Costs:** {cost_bps:g} bps per unit of turnover, risk-free rate {rf:.1%}\n")

    add("## Performance (net of costs)\n")
    out.extend(_table(perf, benchmark, [
        ("CAGR", "CAGR", _pct, True),
        ("Volatility", "Volatility", _pct, False),
        ("Sharpe", "Sharpe", lambda x: f"{x:.2f}", True),
        ("Sharpe 95% CI low", "Sharpe low", lambda x: f"{x:.2f}", None),
        ("Sharpe 95% CI high", "Sharpe high", lambda x: f"{x:.2f}", None),
    ]))
    add("")

    add("## Risk\n")
    out.extend(_table(perf, benchmark, [
        ("Max drawdown", "Max drawdown", _pct, True),
        ("VaR 95% (1d)", "VaR 95% (1d)", lambda x: _pct(x, 2), False),
        ("ES 95% (1d)", "ES 95% (1d)", lambda x: _pct(x, 2), False),
        ("Turnover per rebalance", "Turnover", lambda x: _pct(x, 0), False),
    ]))
    add("")

    add("## Target weights today\n")
    shown = latest.loc[:, (latest > 0.005).any(axis=0)]
    add("| Stock | " + " | ".join(latest.index) + " |")
    add("|---|" + "---:|" * len(latest))
    for ticker in shown.columns:
        cells = []
        for strategy in latest.index:
            weight = shown.loc[strategy, ticker]
            text = _pct(weight, 1)
            cells.append(f"**{text}**" if weight >= cap - 1e-6 else text)
        add(f"| {ticker} | " + " | ".join(cells) + " |")
    add("")

    add("*Bold: best strategy in each column (weights: at the cap). Sharpe 95% CI: Lo (2002). "
        "Stocks are today's large caps, chosen with hindsight, so absolute returns are flattered. "
        "Turnover excludes the initial purchase.*\n")
    return "\n".join(out)
