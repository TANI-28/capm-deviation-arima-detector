from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import pandas as pd

from .arima_forecast import walk_forward_arima_residuals
from .artifacts import ensure_output_dir, save_signal_summary
from .backtest import evaluate_signal_backtest
from .capm import capm_deviation, capm_expected_return_series, estimate_capm
from .config import ProjectConfig
from .data_ingest import fetch_adjusted_close, load_universe, to_returns
from .plotting import plot_capm_vs_residual, plot_residuals
from .signals import build_signal_frame, summarize_signals


def parse_int_tuple(value: str) -> Tuple[int, int, int]:
    parts = [int(x.strip()) for x in value.split(",")]
    if len(parts) != 3:
        raise ValueError("ARIMA order must have 3 comma-separated integers, e.g. 1,0,1")
    return parts[0], parts[1], parts[2]


def parse_float_list(value: str) -> List[float]:
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CAPM deviation detector using ARIMA forecast residuals on Indian large-cap stocks"
    )
    parser.add_argument("--universe", default="data/universe_sample.csv")
    parser.add_argument("--market", default="^NSEI")
    parser.add_argument("--start-date", default="2019-01-01")
    parser.add_argument("--end-date", default="2025-01-01")
    parser.add_argument("--arima-order", default="1,0,1")
    parser.add_argument("--train-window", type=int, default=252)
    parser.add_argument("--signal-z-threshold", type=float, default=2.0)
    parser.add_argument("--risk-free-rate", type=float, default=0.07)
    parser.add_argument("--commission-bps", type=float, default=10.0)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--run-sweep", action="store_true")
    parser.add_argument("--sweep-z-thresholds", default="1.5,2.0,2.5")
    parser.add_argument("--sweep-train-windows", default="180,252,300")
    return parser.parse_args()


def run_single_symbol(
    symbol: str,
    returns: pd.DataFrame,
    market_symbol: str,
    config: ProjectConfig,
    output_dir: Path,
) -> dict:
    stock_returns = returns[symbol].dropna()
    market_returns = returns[market_symbol].reindex(stock_returns.index).dropna()
    stock_returns = stock_returns.reindex(market_returns.index).dropna()

    capm = estimate_capm(stock_returns, market_returns, config.risk_free_rate_annual)
    expected = capm_expected_return_series(market_returns, capm.beta, config.risk_free_rate_annual)
    capm_dev = capm_deviation(stock_returns, expected)

    arima_df = walk_forward_arima_residuals(
        stock_returns,
        order=config.arima_order,
        train_window=config.train_window,
        min_train_obs=config.min_train_obs,
    )
    signal_df = build_signal_frame(arima_df, capm_dev, config.signal_z_threshold)
    summary = summarize_signals(symbol, signal_df)
    backtest = evaluate_signal_backtest(signal_df, config.commission_bps)
    backtest.symbol = symbol

    symbol_dir = output_dir / symbol.replace(".", "_")
    symbol_dir.mkdir(parents=True, exist_ok=True)
    signal_df.to_csv(symbol_dir / "signals.csv")
    save_signal_summary(summary, backtest, symbol_dir / "summary.csv")
    plot_residuals(signal_df, symbol, symbol_dir / "residuals.png")
    plot_capm_vs_residual(signal_df, symbol, symbol_dir / "capm_vs_residual.png")

    return {
        "symbol": symbol,
        "beta": capm.beta,
        "alpha": capm.alpha,
        "r_squared": capm.r_squared,
        "signal_count": summary.signal_count,
        "p_value": summary.p_value,
        "is_significant": summary.is_significant,
        "trades": backtest.trades,
        "hit_rate": backtest.hit_rate,
        "sharpe": backtest.sharpe,
        "cumulative_return": backtest.cumulative_return,
    }


def run_sweep(args: argparse.Namespace, universe: List[str], returns: pd.DataFrame) -> None:
    out_dir = ensure_output_dir(Path(args.output_dir) / "sweep")
    z_thresholds = parse_float_list(args.sweep_z_thresholds)
    train_windows = [int(x.strip()) for x in args.sweep_train_windows.split(",") if x.strip()]
    rows = []

    for z in z_thresholds:
        for window in train_windows:
            cfg = ProjectConfig(
                arima_order=parse_int_tuple(args.arima_order),
                train_window=window,
                signal_z_threshold=z,
                risk_free_rate_annual=args.risk_free_rate,
                commission_bps=args.commission_bps,
                output_dir=Path(args.output_dir),
            )
            for symbol in universe:
                if symbol == args.market:
                    continue
                try:
                    row = run_single_symbol(symbol, returns, args.market, cfg, out_dir / f"z{z}_w{window}")
                    row["z_threshold"] = z
                    row["train_window"] = window
                    rows.append(row)
                except Exception as exc:
                    rows.append(
                        {
                            "symbol": symbol,
                            "z_threshold": z,
                            "train_window": window,
                            "error": str(exc),
                        }
                    )

    sweep = pd.DataFrame(rows)
    if "sharpe" in sweep.columns:
        sweep = sweep.sort_values(["sharpe", "p_value"], ascending=[False, True])
    sweep.to_csv(out_dir / "parameter_sweep.csv", index=False)
    print(f"Parameter sweep completed: {out_dir / 'parameter_sweep.csv'}")


def main() -> None:
    args = parse_args()
    universe = load_universe(args.universe)
    all_symbols = list(dict.fromkeys(universe + [args.market]))
    prices = fetch_adjusted_close(all_symbols, args.start_date, args.end_date)
    returns = to_returns(prices)

    config = ProjectConfig(
        market_symbol=args.market,
        arima_order=parse_int_tuple(args.arima_order),
        train_window=args.train_window,
        signal_z_threshold=args.signal_z_threshold,
        risk_free_rate_annual=args.risk_free_rate,
        commission_bps=args.commission_bps,
        output_dir=Path(args.output_dir),
    )

    if args.run_sweep:
        run_sweep(args, universe, returns)
        return

    out_dir = ensure_output_dir(config.output_dir)
    rows = []
    for symbol in universe:
        if symbol not in returns.columns:
            continue
        if symbol == args.market:
            continue
        try:
            rows.append(run_single_symbol(symbol, returns, args.market, config, out_dir))
        except Exception as exc:
            rows.append({"symbol": symbol, "error": str(exc)})

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "portfolio_summary.csv", index=False)
    print(summary)


if __name__ == "__main__":
    main()
