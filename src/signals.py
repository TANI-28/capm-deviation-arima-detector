from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class SignalSummary:
    symbol: str
    signal_count: int
    mean_arima_residual: float
    mean_capm_deviation: float
    t_stat: float
    p_value: float
    is_significant: bool


def build_signal_frame(
    arima_df: pd.DataFrame,
    capm_deviation: pd.Series,
    z_threshold: float,
) -> pd.DataFrame:
    merged = arima_df.join(capm_deviation.rename("capm_deviation"), how="inner")
    residual_std = merged["arima_residual"].std(ddof=1)
    if residual_std <= 0 or np.isnan(residual_std):
        merged["residual_z"] = np.nan
    else:
        merged["residual_z"] = merged["arima_residual"] / residual_std

    merged["signal"] = 0
    merged.loc[merged["residual_z"] > z_threshold, "signal"] = -1
    merged.loc[merged["residual_z"] < -z_threshold, "signal"] = 1
    merged["anomaly_flag"] = merged["signal"] != 0
    return merged


def summarize_signals(symbol: str, signal_df: pd.DataFrame, alpha: float = 0.05) -> SignalSummary:
    anomaly_returns = signal_df.loc[signal_df["anomaly_flag"], "actual"]
    if len(anomaly_returns) < 5:
        t_stat, p_value = np.nan, np.nan
        significant = False
    else:
        t_stat, p_value = stats.ttest_1samp(anomaly_returns, popmean=0.0, nan_policy="omit")
        significant = bool(p_value < alpha) if not np.isnan(p_value) else False

  return SignalSummary(
      symbol=symbol,
      signal_count=int(signal_df["anomaly_flag"].sum()),
      mean_arima_residual=float(signal_df["arima_residual"].mean()),
      mean_capm_deviation=float(signal_df["capm_deviation"].mean()),
      t_stat=float(t_stat) if not np.isnan(t_stat) else 0.0,
      p_value=float(p_value) if not np.isnan(p_value) else 1.0,
      is_significant=significant,
  )
