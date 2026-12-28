from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import time

for env_name, env_value in {
    "OMP_NUM_THREADS": "1",
    "MKL_THREADING_LAYER": "GNU",
    "KMP_DUPLICATE_LIB_OK": "TRUE",
}.items():
    os.environ.setdefault(env_name, env_value)

import numpy as np
import pandas as pd

from src import config, metrics, models, run_phase3


TUNING_WORK = config.MODELS_DIR / "phase3_work"
DEPTH_WORK = config.MODELS_DIR / "phase6_depth_work"
FITTED_MODELS = (
    "random_forest",
    "quantile_lgbm",
    "lightgbm",
    "xgboost",
    "nb_glm",
    "seasonal_median",
    "random_walk",
    "seasonal_naive",
)


def fit_horizon(horizon: int):
    started = time.monotonic()
    train, holdout, feature_names = run_phase3.prepare(horizon)
    tuned_configs = {
        name: models.tune(name, horizon, train, feature_names, TUNING_WORK)
        for name in FITTED_MODELS
    }
    train = models.purge_for_holdout(train, holdout, horizon)
    first_holdout = pd.to_datetime(holdout["week_start"]).min()
    train_dates = pd.to_datetime(train["week_start"])
    y_true = holdout["y"].to_numpy(float)

    DEPTH_WORK.mkdir(parents=True, exist_ok=True)
    rows = []
    absolute_errors = {name: {} for name in FITTED_MODELS}
    wis_scores = {name: {} for name in FITTED_MODELS}

    for name in FITTED_MODELS:
        spec = models.CANDIDATES[name]
        tuned = tuned_configs[name]

        for depth in config.DEPTHS_YEARS:
            cutoff = first_holdout - pd.Timedelta(weeks=52 * depth)
            depth_train = train[train_dates >= cutoff]
            model = spec["builder"](
                horizon, tuned["transform"], tuned["params"]
            ).fit(depth_train, feature_names)

            if spec["probabilistic"]:
                quantiles = model.predict_quantiles(holdout, feature_names)
                prediction = quantiles[:, models.QUANTILE_LEVELS.index(0.50)]
                score = metrics.wis(y_true, quantiles)
                wis_scores[name][depth] = score
                wis_value = float(score.mean())
            else:
                prediction = model.predict(holdout, feature_names)
                quantiles = np.repeat(
                    prediction[:, None], len(models.QUANTILE_LEVELS), axis=1
                )
                wis_value = np.nan

            assert getattr(model, "converged", True), (
                f"{name} h={horizon} d={depth}: fit did not converge on {len(depth_train)} rows; "
                f"no predictions are written")
            error = np.abs(y_true - prediction)
            absolute_errors[name][depth] = error
            np.save(DEPTH_WORK / f"q_{name}_h{horizon}_d{depth}.npy", quantiles)
            rows.append(
                {
                    "model": name,
                    "family": spec["family"],
                    "depth_years": depth,
                    "horizon": horizon,
                    "mae": float(error.mean()),
                    "wis": wis_value,
                    "n_scored": int(error.size),
                    "n_train_rows": int(len(depth_train)),
                }
            )

    elapsed = time.monotonic() - started
    print(f"h={horizon}: fitted all depths in {elapsed:.1f}s", flush=True)
    return rows, absolute_errors, wis_scores


def pooled_rows(pooled_errors, pooled_wis):
    rows = []
    for name in FITTED_MODELS:
        spec = models.CANDIDATES[name]
        mae = {
            depth: float(np.concatenate(pooled_errors[name][depth]).mean())
            for depth in config.DEPTHS_YEARS
        }
        wis = {
            depth: (
                float(np.concatenate(pooled_wis[name][depth]).mean())
                if spec["probabilistic"]
                else np.nan
            )
            for depth in config.DEPTHS_YEARS
        }
        best_depth = min(mae, key=mae.get)
        best_mae = mae[best_depth]
        total_gain = mae[config.DEPTHS_YEARS[0]] - best_mae

        for depth in config.DEPTHS_YEARS:
            gain_captured = (
                (mae[config.DEPTHS_YEARS[0]] - mae[depth]) / total_gain * 100
                if total_gain > 1e-12
                else 100.0
            )
            rows.append(
                {
                    "model": name,
                    "family": spec["family"],
                    "depth_years": depth,
                    "mae": mae[depth],
                    "wis": wis[depth],
                    "best_depth": best_depth,
                    "diff_vs_best_mae": mae[depth] - best_mae,
                    "pct_improvement_captured": gain_captured,
                    "is_best": depth == best_depth,
                }
            )
    return rows


def main():
    started = time.monotonic()
    pooled_errors = {
        name: {depth: [] for depth in config.DEPTHS_YEARS}
        for name in FITTED_MODELS
    }
    pooled_wis = {
        name: {depth: [] for depth in config.DEPTHS_YEARS}
        for name in FITTED_MODELS
    }
    by_horizon = []

    worker_count = min(6, len(config.HORIZONS))
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        futures = [executor.submit(fit_horizon, h) for h in config.HORIZONS]
        for future in as_completed(futures):
            rows, horizon_errors, horizon_wis = future.result()
            by_horizon.extend(rows)
            for name in FITTED_MODELS:
                for depth in config.DEPTHS_YEARS:
                    pooled_errors[name][depth].append(horizon_errors[name][depth])
                    if depth in horizon_wis[name]:
                        pooled_wis[name][depth].append(horizon_wis[name][depth])

    detail = pd.DataFrame(by_horizon).sort_values(
        ["model", "horizon", "depth_years"]
    )
    detail_path = DEPTH_WORK / "phase6_depth_all_models_by_horizon.csv"
    detail.to_csv(detail_path, index=False)

    pooled = pd.DataFrame(pooled_rows(pooled_errors, pooled_wis)).sort_values(
        ["model", "depth_years"]
    )
    pooled_path = DEPTH_WORK / "phase6_depth_all_models.csv"
    pooled.to_csv(pooled_path, index=False)

    print(pooled.pivot(index="depth_years", columns="model", values="mae").round(3))
    print(f"wrote {detail_path} and {pooled_path}")
    print(f"completed in {(time.monotonic() - started) / 60:.2f} min")


if __name__ == "__main__":
    main()
