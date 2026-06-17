from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    symbol: str
    trades: int
    hit_rate: float
    avg_trade_return: float
    cumulative_return: float
    sharpe: float


def evaluate_signal_backtest(signal_df: pd.DataFrame, commission_bps: float) -> BacktestResult:
    cost = commission_bps / 10_000.0
    trade_returns = []
    for _, row in signal_df.iterrows():
        if row["signal"] == 0:
            continue
        # Mean-reversion: buy negative residual anomaly, sell positive residual anomaly
        trade_return = row["signal"] * row["actual"] - cost
        trade_returns.append(trade_return)

    if not trade_returns:
        return BacktestResult(
            symbol="",
            trades=0,
            hit_rate=0.0,
            avg_trade_return=0.0,
            cumulative_return=0.0,
            sharpe=0.0,
        )

    arr = np.array(trade_returns)
    hit_rate = float((arr > 0).mean())
    avg_trade_return = float(arr.mean())
    cumulative_return = float(np.prod(1.0 + arr) - 1.0)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    sharpe = float((avg_trade_return / std) * np.sqrt(252.0)) if std > 0 else 0.0

    return BacktestResult(
        symbol="",
        trades=len(trade_returns),
        hit_rate=hit_rate,
        avg_trade_return=avg_trade_return,
        cumulative_return=cumulative_return,
        sharpe=sharpe,
    )
