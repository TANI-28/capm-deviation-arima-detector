from __future__ import annotations

from pathlib import Path

import pandas as pd

from .backtest import BacktestResult
from .signals import SignalSummary


def ensure_output_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_signal_summary(summary: SignalSummary, backtest: BacktestResult, path: Path) -> None:
    rows = [
        {"metric": "symbol", "value": summary.symbol},
        {"metric": "signal_count", "value": summary.signal_count},
        {"metric": "mean_arima_residual", "value": summary.mean_arima_residual},
        {"metric": "mean_capm_deviation", "value": summary.mean_capm_deviation},
        {"metric": "t_stat", "value": summary.t_stat},
        {"metric": "p_value", "value": summary.p_value},
        {"metric": "is_significant", "value": int(summary.is_significant)},
        {"metric": "trades", "value": backtest.trades},
        {"metric": "hit_rate", "value": backtest.hit_rate},
        {"metric": "avg_trade_return", "value": backtest.avg_trade_return},
        {"metric": "cumulative_return", "value": backtest.cumulative_return},
        {"metric": "sharpe", "value": backtest.sharpe},
    ]
    pd.DataFrame(rows).to_csv(path, index=False)
