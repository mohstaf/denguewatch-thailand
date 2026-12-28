import os

for env_name, env_value in {
    "OMP_NUM_THREADS": "1",
    "MKL_THREADING_LAYER": "GNU",
    "KMP_DUPLICATE_LIB_OK": "TRUE",
}.items():
    os.environ.setdefault(env_name, env_value)

import time

import numpy as np
import pandas as pd

from src import config, metrics, run_phase3
from scripts.analysis.run_depth_13_models import (
    ENSEMBLES,
    FITTED_MODELS,
    MODEL_META,
    load_quantiles,
)

BLOCK_WEEKS, N_BOOT = 10, 2000
KNEE_TOLERANCES = (5.0, 10.0)


def collect():
    weeks = None
    sums = {m: {d: None for d in config.DEPTHS_YEARS} for m in MODEL_META}
    counts = {m: {d: None for d in config.DEPTHS_YEARS} for m in MODEL_META}
    wsums = {m: {d: None for d in config.DEPTHS_YEARS} for m in MODEL_META}
    by_horizon = []

    for horizon in config.HORIZONS:
        _, holdout, _ = run_phase3.prepare(horizon)
        y_true = holdout["y"].to_numpy(float)
        wk = pd.to_datetime(pd.Series(holdout["week_start"])).to_numpy()
        if weeks is None:
            weeks = np.unique(wk)
            for m in MODEL_META:
                for d in config.DEPTHS_YEARS:
                    sums[m][d] = np.zeros(len(weeks))
                    counts[m][d] = np.zeros(len(weeks))
                    wsums[m][d] = np.zeros(len(weeks))
        assert np.array_equal(np.unique(wk), weeks), f"h{horizon} scores different weeks"
        pos = np.searchsorted(weeks, wk)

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
                error = np.abs(y_true - quantiles[model][:, 2])
                np.add.at(sums[model][depth], pos, error)
                np.add.at(counts[model][depth], pos, 1.0)
                if probabilistic:
                    wis = metrics.wis(y_true, quantiles[model])
                    np.add.at(wsums[model][depth], pos, wis)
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
        print(f"  h{horizon} collected ({len(by_horizon)} rows)", flush=True)

    return weeks, sums, counts, wsums, pd.DataFrame(by_horizon)


def bootstrap_draws(rng, n_weeks):
    n_blocks = int(np.ceil(n_weeks / BLOCK_WEEKS))
    out = []
    for _ in range(N_BOOT):
        starts = rng.integers(0, n_weeks - BLOCK_WEEKS + 1, size=n_blocks)
        out.append(
            np.concatenate([np.arange(s, s + BLOCK_WEEKS) for s in starts])[:n_weeks]
        )
    return np.array(out)


def tie_table(sums, counts, draws, depths):
    means = {d: sums[d].sum() / counts[d].sum() for d in depths}
    best = min(depths, key=lambda d: means[d])
    boot = {d: sums[d][draws].sum(axis=1) / counts[d][draws].sum(axis=1) for d in depths}
    rows = []
    for d in depths:
        diff = boot[d] - boot[best]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append(
            {
                "depth_years": d,
                "value": means[d],
                "se": float(boot[d].std()),
                "diff_vs_best": means[d] - means[best],
                "diff_lo": float(lo),
                "diff_hi": float(hi),
                "tied_with_best": bool(lo <= 0 <= hi),
                "pct_above_best": (means[d] - means[best]) / means[best] * 100.0,
            }
        )
    table = pd.DataFrame(rows)
    table["best_depth"] = best
    tied = table.loc[table.tied_with_best, "depth_years"]
    table["recommended_depth"] = int(tied.min()) if len(tied) else best
    return table


def main():
    t0 = time.time()
    weeks, sums, counts, wsums, by_horizon = collect()
    depths = list(config.DEPTHS_YEARS)
    rng = np.random.default_rng(config.SEED)
    draws = bootstrap_draws(rng, len(weeks))
    print(f"  {len(weeks)} test target weeks, {N_BOOT} block-{BLOCK_WEEKS} draws")

    rows = []
    for model, (display_name, family, probabilistic) in MODEL_META.items():
        mae = tie_table(sums[model], counts[model], draws, depths)
        if probabilistic:
            wis = tie_table(wsums[model], counts[model], draws, depths)
        else:
            wis = None

        knees = {}
        for tol in KNEE_TOLERANCES:
            within = mae.loc[mae.pct_above_best <= tol, "depth_years"]
            knees[tol] = int(within.min()) if len(within) else int(mae.best_depth.iloc[0])

        for _, r in mae.iterrows():
            depth = int(r.depth_years)
            w = wis.loc[wis.depth_years == depth].iloc[0] if wis is not None else None
            rows.append(
                {
                    "model": model,
                    "display_name": display_name,
                    "family": family,
                    "probabilistic": probabilistic,
                    "depth_years": depth,
                    "mae": r.value,
                    "mae_se": r.se,
                    "mae_diff_vs_best": r.diff_vs_best,
                    "mae_diff_lo": r.diff_lo,
                    "mae_diff_hi": r.diff_hi,
                    "mae_tied_with_best": r.tied_with_best,
                    "mae_pct_above_best": r.pct_above_best,
                    "mae_best_depth": int(r.best_depth),
                    "mae_recommended_depth": int(r.recommended_depth),
                    "mae_knee5": knees[5.0],
                    "mae_knee10": knees[10.0],
                    "wis": w.value if w is not None else np.nan,
                    "wis_se": w.se if w is not None else np.nan,
                    "wis_diff_vs_best": w.diff_vs_best if w is not None else np.nan,
                    "wis_diff_lo": w.diff_lo if w is not None else np.nan,
                    "wis_diff_hi": w.diff_hi if w is not None else np.nan,
                    "wis_tied_with_best": w.tied_with_best if w is not None else pd.NA,
                    "wis_pct_above_best": w.pct_above_best if w is not None else np.nan,
                    "wis_best_depth": int(w.best_depth) if w is not None else pd.NA,
                    "wis_recommended_depth": (
                        int(w.recommended_depth) if w is not None else pd.NA
                    ),
                }
            )
        tag = f"MAE best {int(mae.best_depth.iloc[0])}yr, tied from {int(mae.recommended_depth.iloc[0])}yr, within-5% from {knees[5.0]}yr"
        print(f"  {display_name:<18} {tag}")

    out = pd.DataFrame(rows)
    out.to_csv(config.MODELS_DIR / "phase6_depth_13_models_tie.csv", index=False)
    by_horizon.to_csv(
        config.MODELS_DIR / "phase6_depth_13_models_by_horizon.csv", index=False
    )

    rf = out[out.model == "random_forest"].iloc[0]
    stored_mae = pd.read_csv(config.MODELS_DIR / "phase6_depth_mae.csv")
    stored_wis = pd.read_csv(config.MODELS_DIR / "phase6_depth_wis.csv")
    exp_mae = int(stored_mae.loc[stored_mae.recommended, "depth_years"].iloc[0])
    exp_wis = int(stored_wis.loc[stored_wis.recommended, "depth_years"].iloc[0])
    assert int(rf.mae_recommended_depth) == exp_mae, (
        f"random forest MAE window {int(rf.mae_recommended_depth)} != stored {exp_mae}"
    )
    assert int(rf.wis_recommended_depth) == exp_wis, (
        f"random forest WIS window {int(rf.wis_recommended_depth)} != stored {exp_wis}"
    )
    print(f"\n  matches the stored random forest results: MAE {exp_mae} yr, WIS {exp_wis} yr")
    print(f"\n{len(out)} rows in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
