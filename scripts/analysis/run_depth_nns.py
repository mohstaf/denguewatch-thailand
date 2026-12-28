from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import re
import time

for env_name, env_value in {
    "OMP_NUM_THREADS": "1",
    "MKL_THREADING_LAYER": "GNU",
    "KMP_DUPLICATE_LIB_OK": "TRUE",
}.items():
    os.environ.setdefault(env_name, env_value)

import numpy as np
import pandas as pd

from src import config, metrics, run_phase3


PHASE3_WORK = config.MODELS_DIR / "phase3_work"
DEPTH_WORK = config.MODELS_DIR / "phase6_depth_work"
ARCHITECTURES = ("ann", "lstm")
EPOCH_RE = re.compile(r"holdout done \(fixed (\d+) ep")


def read_fixed_epochs(architecture: str, horizon: int) -> int:
    candidates = [
        PHASE3_WORK / f"nn_{architecture}_h{horizon}.log",
        PHASE3_WORK / f"nn_{architecture}_h{horizon}_s{config.SEED}.log",
    ]
    for path in candidates:
        if not path.exists():
            continue
        matches = EPOCH_RE.findall(path.read_text())
        if matches:
            return int(matches[-1])
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"no fixed-epoch record from the model comparison for {architecture} h={horizon}; searched {searched}"
    )


def fit_horizon(horizon: int):
    import torch
    from src import nn_trainer

    torch.set_num_threads(1)
    started = time.monotonic()
    panel, feature_names, static_names, _, train_weeks, holdout_weeks = (
        run_phase3.prep_nn_panel(horizon)
    )
    first_holdout = pd.to_datetime(pd.Series(holdout_weeks)).min()
    province_count = int(panel["province_code_idx"].max()) + 1
    rows = []

    DEPTH_WORK.mkdir(parents=True, exist_ok=True)
    for architecture in ARCHITECTURES:
        fixed_epochs = read_fixed_epochs(architecture, horizon)
        job = {
            **run_phase3.NN_HYPER,
            "arch": architecture,
            "horizon": horizon,
            "feature_cols": feature_names,
            "static_cols": static_names,
        }

        for depth in config.DEPTHS_YEARS:
            cutoff = first_holdout - pd.Timedelta(weeks=52 * depth)
            depth_weeks = [
                week for week in train_weeks if pd.Timestamp(week) >= cutoff
            ]
            stats = nn_trainer.fold_stats(
                panel, depth_weeks, feature_names, static_names
            )
            train_data = nn_trainer.build_windows(
                panel,
                depth_weeks,
                horizon,
                job["seq_len"],
                stats,
                feature_names,
                static_names,
            )
            holdout_data = nn_trainer.build_windows(
                panel,
                holdout_weeks,
                horizon,
                job["seq_len"],
                stats,
                feature_names,
                static_names,
            )
            if train_data is None or holdout_data is None:
                raise RuntimeError(
                    f"could not build {architecture} windows for h={horizon}, depth={depth}"
                )

            quantiles, _ = nn_trainer.train_predict(
                train_data,
                None,
                holdout_data,
                job,
                province_count,
                fixed_epochs=fixed_epochs,
            )
            np.save(
                DEPTH_WORK / f"q_{architecture}_h{horizon}_d{depth}.npy",
                quantiles,
            )
            y_true = holdout_data["y"]
            rows.append(
                {
                    "model": architecture,
                    "horizon": horizon,
                    "depth_years": depth,
                    "mae": float(np.abs(y_true - quantiles[:, 2]).mean()),
                    "wis": float(metrics.wis(y_true, quantiles).mean()),
                    "n_scored": int(len(y_true)),
                    "n_train_weeks": int(len(depth_weeks)),
                    "fixed_epochs": fixed_epochs,
                }
            )

    print(
        f"h={horizon}: ANN and LSTM depths fitted in {time.monotonic() - started:.1f}s",
        flush=True,
    )
    return rows


def main():
    started = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(fit_horizon, h) for h in config.HORIZONS]
        for future in as_completed(futures):
            rows.extend(future.result())

    result = pd.DataFrame(rows).sort_values(
        ["model", "horizon", "depth_years"]
    )
    output = DEPTH_WORK / "depth_nns_by_horizon.csv"
    result.to_csv(output, index=False)
    print(f"wrote {output} in {time.monotonic() - started:.1f}s")


if __name__ == "__main__":
    main()
