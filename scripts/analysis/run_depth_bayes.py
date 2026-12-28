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


DEPTH_WORK = config.MODELS_DIR / "phase6_depth_work"


def fit_depth(horizon: int, depth: int):
    train, holdout, feature_names = run_phase3.prepare(horizon)
    train = models.purge_for_holdout(train, holdout, horizon)
    cutoff = pd.to_datetime(holdout["week_start"]).min() - pd.Timedelta(
        weeks=52 * depth
    )
    depth_train = train[pd.to_datetime(train["week_start"]) >= cutoff]

    quantiles = run_phase3.bayes_fit_predict(
        depth_train, holdout, feature_names, f"depth_h{horizon}_d{depth}"
    )
    DEPTH_WORK.mkdir(parents=True, exist_ok=True)
    np.save(DEPTH_WORK / f"q_bayes_h{horizon}_d{depth}.npy", quantiles)

    y_true = holdout["y"].to_numpy(float)
    return {
        "model": "bayes",
        "horizon": horizon,
        "depth_years": depth,
        "mae": float(np.abs(y_true - quantiles[:, 2]).mean()),
        "wis": float(metrics.wis(y_true, quantiles).mean()),
        "n_scored": int(len(y_true)),
        "n_train_rows": int(len(depth_train)),
    }


def main():
    started = time.monotonic()
    tasks = [
        (horizon, depth)
        for horizon in config.HORIZONS
        for depth in config.DEPTHS_YEARS
    ]
    rows = []

    with ProcessPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(fit_depth, horizon, depth) for horizon, depth in tasks]
        for completed, future in enumerate(as_completed(futures), start=1):
            rows.append(future.result())
            if completed % 10 == 0 or completed == len(tasks):
                print(f"Bayesian fits: {completed}/{len(tasks)}", flush=True)

    result = pd.DataFrame(rows).sort_values(["horizon", "depth_years"])
    output = DEPTH_WORK / "depth_bayes_by_horizon.csv"
    result.to_csv(output, index=False)
    print(f"wrote {output} in {time.monotonic() - started:.1f}s")


if __name__ == "__main__":
    main()
