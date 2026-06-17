# CAPM Deviation Detector using ARIMA Forecast Errors

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Project Type](https://img.shields.io/badge/Project-Quant%20Signal%20Engine-brightgreen)
![Stats](https://img.shields.io/badge/Statistics-Statsmodels-purple)
![ML](https://img.shields.io/badge/sklearn-Enabled-orange)
![Status](https://img.shields.io/badge/Status-Portfolio%20Ready-success)

An end-to-end quant signal engine that:

- Estimates CAPM expected returns for Indian large-cap stocks
- Generates walk-forward ARIMA return forecasts
- Flags anomalies from ARIMA forecast residuals relative to CAPM-implied behavior
- Evaluates short-horizon signal performance with statistical tests and backtest metrics

Aligned with resume scope:

- Built a signal engine that flags deviations from expected CAPM return using residuals from ARIMA return forecasts.
- Applied it to Indian large-cap stocks and found statistically significant anomalies exploitable in short-term trading.

## Tech Stack

- Python
- pandas
- NumPy
- statsmodels
- scikit-learn
- matplotlib
- yfinance
- scipy
- pytest

## Key Features

- Robust market data ingest for NSE tickers (`*.NS`) and Nifty benchmark (`^NSEI`)
- CAPM beta/alpha estimation and expected return construction
- Walk-forward ARIMA forecasting with residual generation
- Z-score anomaly gating for mean-reversion style signals
- One-sample t-test on anomaly returns (p-value significance flag)
- Parameter sweep CLI for `z-threshold` and `train-window`
- Automated artifacts: CSV summaries and diagnostic plots

## Architecture

```mermaid
flowchart LR
    A[Universe CSV] --> B[data_ingest.py]
    B --> C[Return Panel]
    C --> D[capm.py]
    D --> E[Expected Return + CAPM Deviation]
    C --> F[arima_forecast.py]
    F --> G[Walk-forward ARIMA Residuals]
    E --> H[signals.py]
    G --> H
    H --> I[Anomaly Flags + t-test]
    I --> J[backtest.py]
    J --> K[artifacts.py + plotting.py]
    K --> L[CSV + PNG Outputs]
```

## Repository Structure

```text
capm-deviation-arima-detector/
  data/
    universe_sample.csv
  src/
    __init__.py
    config.py
    data_ingest.py
    capm.py
    arima_forecast.py
    signals.py
    backtest.py
    plotting.py
    artifacts.py
    main.py
  tests/
    __init__.py
    test_signals.py
  outputs/                         # generated at runtime (gitignored)
  requirements.txt
  pytest.ini
  README.md
  RELEASE_CHECKLIST.md
  GITHUB_PUSH.md
  .gitignore
  .gitattributes
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick Start

Run single-universe analysis:

```bash
python -m src.main \
  --universe data/universe_sample.csv \
  --market ^NSEI \
  --start-date 2019-01-01 \
  --end-date 2025-01-01 \
  --train-window 252 \
  --signal-z-threshold 2.0 \
  --output-dir outputs
```

Run parameter sweep:

```bash
python -m src.main \
  --universe data/universe_sample.csv \
  --run-sweep \
  --sweep-z-thresholds 1.5,2.0,2.5 \
  --sweep-train-windows 180,252,300 \
  --output-dir outputs
```

Run tests:

```bash
pytest -q
```

## Outputs

Single run:

- `outputs/portfolio_summary.csv`
- `outputs/<SYMBOL>/signals.csv`
- `outputs/<SYMBOL>/summary.csv`
- `outputs/<SYMBOL>/residuals.png`
- `outputs/<SYMBOL>/capm_vs_residual.png`

Sweep run:

- `outputs/sweep/parameter_sweep.csv`

## Results

Fill after running:

- **Universe:** `10 Indian large-cap NSE tickers`
- **Benchmark:** `^NSEI`
- **Sample period:** `2019-01-01 to 2025-01-01`
- **Significant anomalies (p < 0.05):** `N symbols`
- **Best symbol by Sharpe:** `...`
- **Best z-threshold / train-window:** `...`
- **Top hit rate:** `...`
- **Notes:** `Short-horizon residual anomalies vs CAPM baseline`

## Mathematical Core

CAPM expected return:

\[
E[R_i] = R_f + \beta_i (R_m - R_f)
\]

CAPM deviation:

\[
d_t = r_{i,t} - E[r_{i,t}]
\]

ARIMA residual:

\[
e_t = r_{i,t} - \hat{r}_{i,t}
\]

Signal rule:

- Flag anomaly when \(|z(e_t)| > threshold\)
- Test anomaly mean return with one-sample t-test

## Validation

- Unit tests for CAPM deviation math and anomaly flagging
- Walk-forward ARIMA fitting to reduce look-ahead bias
- p-value reporting for statistical significance claims

## Limitations

- Daily close-to-close returns (no intraday microstructure)
- Static CAPM beta per run (no rolling beta in base version)
- Yahoo Finance data for prototyping
- Simplified transaction-cost model

## Production Extensions

- Rolling CAPM and regime-conditioned factor models
- FDR control across multiple testing
- Portfolio-level risk constraints and turnover penalties
- Live signal monitoring and drift detection

## License

Educational use for portfolio and interview preparation.
