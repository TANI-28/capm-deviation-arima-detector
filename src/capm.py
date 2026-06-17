from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm


@dataclass
class CapmMetrics:
    alpha: float
    beta: float
    expected_return_daily: float
    r_squared: float


def estimate_capm(
    stock_returns: pd.Series,
    market_returns: pd.Series,
    risk_free_rate_annual: float,
) -> CapmMetrics:
    aligned = pd.concat([stock_returns, market_returns], axis=1, join="inner").dropna()
    aligned.columns = ["stock", "market"]
    rf_daily = risk_free_rate_annual / 252.0

    stock_excess = aligned["stock"] - rf_daily
    market_excess = aligned["market"] - rf_daily
    model = sm.OLS(stock_excess, sm.add_constant(market_excess)).fit()

    alpha = float(model.params.iloc[0])
    beta = float(model.params.iloc[1])
    market_mean_excess = float(market_excess.mean())
    expected_return_daily = rf_daily + beta * market_mean_excess
    r_squared = float(model.rsquared)

    return CapmMetrics(
        alpha=alpha,
        beta=beta,
        expected_return_daily=expected_return_daily,
        r_squared=r_squared,
    )


def capm_expected_return_series(
    market_returns: pd.Series,
    beta: float,
    risk_free_rate_annual: float,
) -> pd.Series:
    rf_daily = risk_free_rate_annual / 252.0
    market_excess = market_returns - rf_daily
    return rf_daily + beta * market_excess


def capm_deviation(actual_returns: pd.Series, expected_returns: pd.Series) -> pd.Series:
    return actual_returns - expected_returns
