import numpy as np
import pandas as pd

from src.capm import capm_deviation, capm_expected_return_series
from src.signals import build_signal_frame, summarize_signals


def test_build_signal_frame_flags_extreme_residuals():
    dates = pd.date_range("2024-01-01", periods=100, freq="B")
    arima_df = pd.DataFrame(
        {
            "actual": np.random.normal(0, 0.01, 100),
            "forecast": np.zeros(100),
            "arima_residual": np.random.normal(0, 0.01, 100),
        },
        index=dates,
    )
    arima_df.iloc[10, arima_df.columns.get_loc("arima_residual")] = 0.05
    arima_df.iloc[20, arima_df.columns.get_loc("arima_residual")] = -0.05
    capm_dev = pd.Series(np.zeros(100), index=dates)
    out = build_signal_frame(arima_df, capm_dev, z_threshold=2.0)
    assert out["anomaly_flag"].sum() >= 2


def test_capm_deviation_is_actual_minus_expected():
    idx = pd.date_range("2024-01-01", periods=5, freq="B")
    actual = pd.Series([0.01, 0.02, -0.01, 0.0, 0.03], index=idx)
    expected = pd.Series([0.005, 0.01, 0.0, 0.0, 0.01], index=idx)
    dev = capm_deviation(actual, expected)
    assert np.allclose(dev.values, actual.values - expected.values)
