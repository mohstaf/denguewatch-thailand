from __future__ import annotations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_XLSX = ROOT / "TRENDS.xlsx"
WEATHER_XLSX = ROOT / "weather.xlsx"

MODELS_DIR = ROOT / "models"
DEPLOY_DIR = MODELS_DIR / "deployment"


def predictions_path(horizon: int) -> Path:
    return MODELS_DIR / f"predictions_h{horizon}.parquet"

TARGET_COMPONENTS = ["df", "dhf", "dss"]

Y_LAGS = [1, 2, 3, 4]
Y_LAGS_CANDIDATE = [8, 12]
PRIOR_YEAR = True
CLIMATE_LAGS = {
    "temp_mean":       [1, 2, 4, 8],
    "total_precip_mm": [2, 4, 8, 12],
    "rh_mean":         [1, 2, 4, 8],
}
N_HARMONICS = 2
CATEGORICAL = ["province_code", "pandemic_phase"]

PANDEMIC_START = "2020-01-01"
PANDEMIC_END = "2022-12-31"
PANDEMIC_LEVELS = ["Pre-pandemic", "Pandemic", "Rebound"]
POP_OFFSET = "population"
DENSITY_COVARIATE = "pop_density"


SEASONAL_MEDIAN_YEARS = 8

HORIZONS = list(range(1, 14))
DEPLOYED_HORIZONS = [1, 2, 3, 4]
DEPTHS_YEARS = [1, 2, 3, 4, 5, 6, 7, 8]
HOLDOUT_FRAC = 0.20
SEED = 42

DEPLOYED_MODEL: str | None = "random_forest"

QUANTILE_LEVELS = [0.05, 0.25, 0.50, 0.75, 0.95]
OUTBREAK_PERCENTILE = 0.90

INNER_FOLDS = 5
VAL_WEEKS = 26
EMBARGO_WEEKS = 1

OPTUNA_PATIENCE = 60
OPTUNA_MAX_TRIALS = 400

PRED_CAP = 50000.0
