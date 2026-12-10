# Portfolio Optimizer: walk-forward backtest

Compares four long-only portfolio strategies on a basket of stocks, tested the way a risk or portfolio team would test them: **out of sample, with transaction costs, and with confidence intervals on the results.**

| Strategy | Idea |
|---|---|
| Equal weight | 1/N, the naive benchmark |
| Min variance | Lowest-volatility portfolio |
| Risk parity | Every stock contributes the same share of portfolio risk |
| Max Sharpe | Best return per unit of risk, with shrunk expected returns |

## Why walk-forward

Every month, each strategy re-estimates its inputs on the **previous 2 years only**, chooses its weights, and holds them until the next rebalance. Nothing from the future is used. The test suite checks this directly: changing the last 120 days of data leaves all earlier results identical.

Inputs are deliberately conservative, because optimisers amplify estimation error:

- **Covariance:** Ledoit-Wolf shrinkage instead of the raw sample matrix.
- **Expected returns:** pulled 70% toward the cross-sectional average (they are the noisiest input).
- **Constraints:** long-only, maximum 25% per stock.
- **Costs:** 5 bps per unit of turnover, weights drift between rebalances.

## Quick start

```
git clone https://github.com/bloomben78/portfolio_optimizer.git
cd portfolio_optimizer
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m portfolio_optimizer
```

Run it from the repository root. With your own data:

```
python -m portfolio_optimizer --csv prices.csv --tickers AAPL,MSFT,JNJ --benchmark none
```

The CSV needs a date column followed by one price column per ticker.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--tickers` | 15 US large caps | Comma-separated tickers |
| `--benchmark` | SPY | Benchmark ticker, or `none` |
| `--csv` | | Price file instead of Yahoo Finance |
| `--years` | 8 | Years of history downloaded |
| `--window` | 504 | Estimation window, in trading days |
| `--step` | 21 | Days between rebalances |
| `--max-weight` | 0.25 | Cap on each weight |
| `--cost-bps` | 5 | Cost per unit of turnover |
| `--rf` | 0.0 | Annual risk-free rate |
| `--mu-shrink` | 0.7 | Shrinkage of expected returns, from 0 to 1 |

## Output

Written to `output/`: a short `report.md`, `performance.csv`, `weights_today.csv` and four charts.

### Performance (net of costs)

| Strategy | CAGR | Volatility | Sharpe | Sharpe 95% CI low | Sharpe 95% CI high |
|---|---:|---:|---:|---:|---:|
| Equal weight | **15.9%** | 15.2% | **1.05** | 0.05 | 2.04 |
| Min variance | 9.3% | **12.5%** | 0.77 | -0.14 | 1.69 |
| Risk parity | 13.2% | 13.6% | 0.99 | 0.01 | 1.96 |
| Max Sharpe | 10.0% | 13.1% | 0.79 | -0.13 | 1.71 |
| SPY | 13.0% | 16.8% | 0.81 | -0.11 | 1.74 |

### Risk

| Strategy | Max drawdown | VaR 95% (1d) | ES 95% (1d) | Turnover per rebalance |
|---|---:|---:|---:|---:|
| Equal weight | -25.1% | 1.46% | 2.17% | 5% |
| Min variance | **-18.6%** | **1.19%** | **1.71%** | 10% |
| Risk parity | -22.1% | 1.32% | 1.93% | **5%** |
| Max Sharpe | -22.7% | 1.30% | 1.83% | 22% |
| SPY | -24.5% | 1.64% | 2.45% | n/a |

### Target weights today

| Stock | Equal weight | Min variance | Risk parity | Max Sharpe |
|---|---:|---:|---:|---:|
| AAPL | 6.7% | 0.0% | 5.0% | 0.9% |
| MSFT | 6.7% | 11.0% | 6.6% | 7.3% |
| AMZN | 6.7% | 1.1% | 4.8% | 0.0% |
| GOOGL | 6.7% | 5.8% | 5.6% | 11.9% |
| JNJ | 6.7% | 16.1% | 10.0% | **25.0%** |
| V | 6.7% | 1.0% | 6.0% | 7.3% |
| JPM | 6.7% | 8.2% | 6.1% | 7.8% |
| PG | 6.7% | 11.8% | 8.6% | 0.0% |
| KO | 6.7% | **25.0%** | 11.5% | **25.0%** |
| UNH | 6.7% | 4.1% | 6.2% | 0.0% |
| WMT | 6.7% | 4.4% | 6.7% | 6.3% |
| DIS | 6.7% | 0.0% | 5.1% | 0.0% |
| HD | 6.7% | 0.0% | 5.7% | 0.0% |
| NVDA | 6.7% | 4.5% | 4.8% | 2.7% |
| PFE | 6.7% | 6.9% | 7.3% | 5.8% |

![Growth of 100](docs/1_equity.png)
![Drawdowns](docs/2_drawdown.png)
![Target weights today](docs/3_weights.png)
![Efficient frontier](docs/4_frontier.png)

## How to read the results

- The Sharpe ratio comes with a 95% confidence interval. Over a few years the intervals are wide and usually overlap, so most gaps between strategies cannot be told apart from luck.
- Risk-based strategies (min variance, risk parity) are the ones most likely to show a real, repeatable effect, because covariances are estimated far more precisely than expected returns.
- It is common for equal weight to be hard to beat after costs (DeMiguel, Garlappi and Uppal, 2009).
- VaR and Expected Shortfall are historical, on 1-day realised returns of each strategy.

## Limitations

- **Survivorship bias:** the default stocks are today's large companies, picked with hindsight. This flatters every strategy, so compare strategies with each other rather than reading absolute returns.
- Returns are assumed stable enough over a 2-year window to estimate; regime changes break this.
- Costs are a flat rate: no bid-ask spread model, no market impact, no taxes.
- Price forecasting by machine learning is intentionally left out. Predicting prices from past prices on a random train/test split leaks future information and does not hold up out of sample.

## Project structure

```
portfolio_optimizer/
    data.py         Yahoo Finance and CSV loading
    estimators.py   shrunk covariance and shrunk expected returns
    optimizers.py   min variance, max Sharpe, risk parity, efficient frontier
    backtest.py     walk-forward engine with drift and costs
    metrics.py      CAGR, volatility, Sharpe with CI, drawdown, VaR, ES
    charts.py       four charts
    report.py       Markdown report
    __main__.py     command-line entry point
```

## Disclaimer

Educational project, not investment advice.

## Tests

    pip install pytest
    python -m pytest tests -q
