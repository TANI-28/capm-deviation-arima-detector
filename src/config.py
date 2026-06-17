from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectConfig:
    market_symbol: str = "^NSEI"
    risk_free_rate_annual: float = 0.07
    arima_order: tuple[int, int, int] = (1, 0, 1)
    forecast_horizon: int = 1
    train_window: int = 252
    signal_z_threshold: float = 2.0
    min_train_obs: int = 180
    commission_bps: float = 10.0
    output_dir: Path = Path("outputs")
