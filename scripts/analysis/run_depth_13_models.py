import numpy as np
import pandas as pd

from src import config, metrics, run_phase3


DEPTH_WORK = config.MODELS_DIR / "phase6_depth_work"
FITTED_MODELS = (
    "random_forest",
    "quantile_lgbm",
    "lightgbm",
    "xgboost",
    "lstm",
    "ann",
    "bayes",
    "nb_glm",
    "seasonal_median",
    "random_walk",
    "seasonal_naive",
)
ENSEMBLES = {
    "ens_mldl": ("random_forest", "quantile_lgbm", "lstm", "ann"),
    "ens_all": (
        "nb_glm",
        "bayes",
        "random_forest",
        "quantile_lgbm",
        "lstm",
        "ann",
    ),
}
MODEL_META = {
    "random_forest": ("Random Forest", "Tree ensembles", True),
    "ens_mldl": ("ML/DL ensemble", "Ensemble", True),
    "ens_all": ("All-arms ensemble", "Ensemble", True),
    "quantile_lgbm": ("Quantile-LGBM", "Tree ensembles", True),
    "lightgbm": ("LightGBM", "Tree ensembles", False),
    "xgboost": ("XGBoost", "Tree ensembles", False),
    "lstm": ("LSTM", "Neural", True),
    "ann": ("ANN", "Neural", True),
    "bayes": ("Bayesian", "Statistical / Bayesian", True),
    "nb_glm": ("NB-GLM", "Statistical / Bayesian", True),
    "seasonal_median": ("Seasonal median", "Baselines", False),
    "random_walk": ("Random walk", "Baselines", False),
    "seasonal_naive": ("Seasonal naive", "Baselines", False),
}


def load_quantiles(model: str, horizon: int, depth: int, rows: int):
    path = DEPTH_WORK / f"q_{model}_h{horizon}_d{depth}.npy"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run the depth-fitting stages first")
    quantiles = np.load(path)
    if quantiles.shape != (rows, 5):
        raise ValueError(
            f"{path} has shape {quantiles.shape}; expected {(rows, 5)}"
        )
    if not np.isfinite(quantiles).all():
        raise ValueError(f"{path} contains non-finite predictions")
    return quantiles


def main():
    by_horizon = []
    pooled_errors = {
        model: {depth: [] for depth in config.DEPTHS_YEARS}
        for model in MODEL_META
    }
    pooled_wis = {
        model: {depth: [] for depth in config.DEPTHS_YEARS}
        for model in MODEL_META
    }

    for horizon in config.HORIZONS:
        _, holdout, _ = run_phase3.prepare(horizon)
        y_true = holdout["y"].to_numpy(float)

        for depth in config.DEPTHS_YEARS:
            quantiles = {
                model: load_quantiles(model, horizon, depth, len(y_true))
                for model in FITTED_MODELS
            }
            for ensemble, components in ENSEMBLES.items():
                combined = np.median(
                    np.stack([quantiles[name] for name in components]), axis=0
                )
                quantiles[ensemble] = np.sort(combined, axis=1)

            for model, (display_name, family, probabilistic) in MODEL_META.items():
                prediction = quantiles[model][:, 2]
                error = np.abs(y_true - prediction)
                pooled_errors[model][depth].append(error)
                if probabilistic:
                    wis = metrics.wis(y_true, quantiles[model])
                    pooled_wis[model][depth].append(wis)
                    wis_value = float(wis.mean())
                else:
                    wis_value = np.nan
                by_horizon.append(
                    {
                        "model": model,
                        "display_name": display_name,
                        "family": family,
                        "probabilistic": probabilistic,
                        "depth_years": depth,
                        "horizon": horizon,
                        "mae": float(error.mean()),
                        "wis": wis_value,
                        "n_scored": int(error.size),
                    }
                )

    detail = pd.DataFrame(by_horizon).sort_values(
        ["model", "horizon", "depth_years"]
    )
    detail_path = DEPTH_WORK / "phase6_depth_13_models_by_horizon.csv"
    detail.to_csv(detail_path, index=False)

    pooled_rows = []
    for model, (display_name, family, probabilistic) in MODEL_META.items():
        mae = {
            depth: float(np.concatenate(pooled_errors[model][depth]).mean())
            for depth in config.DEPTHS_YEARS
        }
        wis = {
            depth: (
                float(np.concatenate(pooled_wis[model][depth]).mean())
                if probabilistic
                else np.nan
            )
            for depth in config.DEPTHS_YEARS
        }
        best_depth = min(mae, key=mae.get)
        best_mae = mae[best_depth]
        first_mae = mae[config.DEPTHS_YEARS[0]]
        total_gain = first_mae - best_mae

        for depth in config.DEPTHS_YEARS:
            gain_captured = (
                (first_mae - mae[depth]) / total_gain * 100
                if total_gain > 1e-12
                else 100.0
            )
            pooled_rows.append(
                {
                    "model": model,
                    "display_name": display_name,
                    "family": family,
                    "probabilistic": probabilistic,
                    "depth_years": depth,
                    "mae": mae[depth],
                    "wis": wis[depth],
                    "best_depth": best_depth,
                    "diff_vs_best_mae": mae[depth] - best_mae,
                    "pct_improvement_captured": gain_captured,
                    "is_best": depth == best_depth,
                }
            )

    pooled = pd.DataFrame(pooled_rows).sort_values(["model", "depth_years"])
    pooled_path = DEPTH_WORK / "phase6_depth_13_models.csv"
    pooled.to_csv(pooled_path, index=False)

    print(pooled.pivot(index="depth_years", columns="display_name", values="mae").round(3))
    print(f"wrote {detail_path} and {pooled_path}")


if __name__ == "__main__":
    main()
