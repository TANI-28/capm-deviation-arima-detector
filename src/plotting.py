from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_residuals(signal_df: pd.DataFrame, symbol: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    signal_df["actual"].plot(ax=axes[0], label="Actual Return", color="tab:blue")
    signal_df["forecast"].plot(ax=axes[1], label="ARIMA Forecast", color="tab:orange")
    signal_df["arima_residual"].plot(ax=axes[2], label="ARIMA Residual", color="tab:green")
    axes[2].axhline(0.0, color="black", linewidth=1)

    anomalies = signal_df[signal_df["anomaly_flag"]]
    axes[2].scatter(anomalies.index, anomalies["arima_residual"], color="red", s=12, label="Anomaly")

    axes[0].set_title(f"{symbol} Returns and ARIMA Residual Anomalies")
    axes[0].legend()
    axes[1].legend()
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_capm_vs_residual(signal_df: pd.DataFrame, symbol: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(signal_df["capm_deviation"], signal_df["arima_residual"], alpha=0.5, s=10)
    ax.axhline(0.0, color="black", linewidth=1)
    ax.axvline(0.0, color="black", linewidth=1)
    ax.set_xlabel("CAPM Deviation")
    ax.set_ylabel("ARIMA Residual")
    ax.set_title(f"{symbol}: CAPM Deviation vs ARIMA Residual")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
