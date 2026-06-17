from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


@dataclass
class ArimaForecastResult:
    forecast: float
    residual: float
    fitted_values: pd.Series
    residuals: pd.Series


def fit_arima_and_forecast(
    series: pd.Series,
    order: Tuple[int, int, int],
    train_window: int,
    forecast_index: int,
) -> ArimaForecastResult:
    if forecast_index < train_window:
        raise ValueError("forecast_index must be >= train_window")

    train = series.iloc[forecast_index - train_window : forecast_index]
    actual = float(series.iloc[forecast_index])
    model = ARIMA(train, order=order).fit()
    forecast = float(model.forecast(steps=1).iloc[0])
    residual = actual - forecast
    fitted = pd.Series(model.fittedvalues, index=train.index)
    resid = train - fitted
    return ArimaForecastResult(
        forecast=forecast,
        residual=residual,
        fitted_values=fitted,
        residuals=resid,
    )


def walk_forward_arima_residuals(
    series: pd.Series,
    order: Tuple[int, int, int],
    train_window: int,
    min_train_obs: int,
) -> pd.DataFrame:
    rows = []
    start = max(train_window, min_train_obs)
    for idx in range(start, len(series)):
        result = fit_arima_and_forecast(series, order, train_window, idx)
        rows.append(
            {
                "date": series.index[idx],
                "actual": float(series.iloc[idx]),
                "forecast": result.forecast,
                "arima_residual": result.residual,
            }
        )
    return pd.DataFrame(rows).set_index("date")
