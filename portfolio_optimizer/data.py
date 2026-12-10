"""Price loading: Yahoo Finance for a list of tickers, or a CSV with one column per ticker."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT_TICKERS = ["AAPL", "MSFT", "AMZN", "GOOGL", "JNJ", "V", "JPM", "PG", "KO",
                   "UNH", "WMT", "DIS", "HD", "NVDA", "PFE"]


def load_prices(
    tickers: list[str],
    benchmark: str | None = "SPY",
    csv: Path | None = None,
    years: float = 8,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Return (asset prices, benchmark prices). Dividends and splits are adjusted."""
    if csv is not None:
        frame = _from_csv(Path(csv))
    else:
        frame = _from_yahoo(sorted(set(tickers + ([benchmark] if benchmark else []))), years)

    bench = frame[benchmark] if benchmark and benchmark in frame.columns else None
    assets = frame[[t for t in tickers if t in frame.columns and t != benchmark]]
    missing = [t for t in tickers if t not in assets.columns and t != benchmark]
    if missing:
        print(f"warning: no data for {', '.join(missing)}, they are left out")

    # keep only dates where every asset has a price
    assets = assets.dropna()
    if bench is not None:
        bench = bench.reindex(assets.index).ffill()
    if (assets <= 0).any().any():
        raise ValueError("prices must be strictly positive")
    return assets, bench


def _from_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    return frame.sort_index().astype(float)


def _from_yahoo(symbols: list[str], years: float) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("yfinance is not installed: pip install yfinance") from exc

    start = pd.Timestamp.today().normalize() - pd.Timedelta(days=int(years * 365.25))
    raw = yf.download(symbols, start=start, auto_adjust=True, progress=False)
    if raw.empty:
        raise RuntimeError("no data received from Yahoo Finance")
    return raw["Close"].sort_index()
