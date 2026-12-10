"""Entry point: python -m portfolio_optimizer --years 8 --max-weight 0.25"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from portfolio_optimizer.backtest import build_strategies, walk_forward
from portfolio_optimizer.charts import (
    save_drawdown_chart, save_equity_chart, save_frontier_chart, save_weights_chart,
)
from portfolio_optimizer.data import DEFAULT_TICKERS, load_prices
from portfolio_optimizer.estimators import shrunk_covariance, shrunk_mean
from portfolio_optimizer.metrics import performance_table
from portfolio_optimizer.optimizers import efficient_frontier
from portfolio_optimizer.report import build_report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Walk-forward backtest of portfolio optimisation strategies")
    p.add_argument("--tickers", default=",".join(DEFAULT_TICKERS), help="comma-separated tickers")
    p.add_argument("--benchmark", default="SPY", help="benchmark ticker, or 'none'")
    p.add_argument("--csv", type=Path, help="prices file: date column, then one column per ticker")
    p.add_argument("--years", type=float, default=8, help="years of history to download")
    p.add_argument("--window", type=int, default=504, help="estimation window in trading days")
    p.add_argument("--step", type=int, default=21, help="days between rebalances")
    p.add_argument("--max-weight", type=float, default=0.25, help="cap on each weight")
    p.add_argument("--cost-bps", type=float, default=5.0, help="cost per unit of turnover, in bps")
    p.add_argument("--rf", type=float, default=0.0, help="annual risk-free rate, e.g. 0.03")
    p.add_argument("--mu-shrink", type=float, default=0.7, help="shrinkage of expected returns, 0 to 1")
    p.add_argument("--out", type=Path, default=Path("output"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    benchmark = None if args.benchmark.lower() == "none" else args.benchmark.upper()

    prices, bench_prices = load_prices(tickers, benchmark, args.csv, args.years)
    returns = prices.pct_change().dropna()
    strategies = build_strategies(args.max_weight, args.rf, args.mu_shrink)

    result = walk_forward(returns, strategies, args.window, args.step, args.cost_bps)
    oos = result.returns.copy()
    if bench_prices is not None:
        oos[benchmark] = bench_prices.pct_change().reindex(oos.index)
        oos = oos.dropna()
    perf = performance_table(oos, args.rf, result.turnover)

    # what the strategies would hold today, from the latest estimation window
    recent = returns.iloc[-args.window:]
    today = pd.DataFrame({name: pd.Series(fn(recent.to_numpy()), index=returns.columns)
                          for name, fn in strategies.items()}).T
    mu, cov = shrunk_mean(recent, args.mu_shrink), shrunk_covariance(recent)
    frontier = efficient_frontier(mu, cov, args.max_weight)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    save_equity_chart(oos, out / "1_equity.png", benchmark)
    save_drawdown_chart(oos, out / "2_drawdown.png", benchmark)
    save_weights_chart(today, out / "3_weights.png")
    save_frontier_chart(list(returns.columns), mu, cov, frontier, today, out / "4_frontier.png")
    perf.to_csv(out / "performance.csv")
    today.T.to_csv(out / "weights_today.csv")

    report = build_report(perf, benchmark, oos.index[0], oos.index[-1], returns.shape[1],
                          args.window, args.step, args.max_weight, args.cost_bps, args.rf,
                          args.mu_shrink, today)
    (out / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Files written to {out.resolve()}")


if __name__ == "__main__":
    main()
