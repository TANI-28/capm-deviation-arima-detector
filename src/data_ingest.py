from __future__ import annotations

from typing import Iterable, List

import pandas as pd
import yfinance as yf


def load_universe(path: str) -> List[str]:
    df = pd.read_csv(path)
    if "symbol" not in df.columns:
        raise ValueError("Universe file must contain a 'symbol' column")
    symbols = df["symbol"].astype(str).str.strip().tolist()
    if not symbols:
        raise ValueError("Universe file is empty")
    return symbols


def fetch_adjusted_close(symbols: Iterable[str], start_date: str, end_date: str) -> pd.DataFrame:
    tickers = list(symbols)
    raw = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
        group_by="column",
    )
    if raw.empty:
        raise ValueError("No market data returned for requested symbols and date range")

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:
        prices = raw[["Close"]].copy()
        prices.columns = [tickers[0]]

    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices = prices.sort_index().ffill().dropna(how="all")
    prices = prices.dropna(axis=1, how="all")
    return prices


def to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    returns = prices.pct_change().dropna(how="all")
    return returns.dropna(axis=1, how="all")
