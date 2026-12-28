import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import numpy as np
import pandas as pd
from src import config, data, metrics, run_phase3
from scripts.analysis.run_depth_13_models import DEPTH_WORK, ENSEMBLES

PRECISION_FLOOR = 0.50
KNEE_TOL = 0.05
FROM_DEPTH_STORE = ("random_forest", "quantile_lgbm", "lightgbm", "xgboost", "lstm", "ann", "bayes",
                    "nb_glm", "seasonal_median")
NO_HISTORY = ("random_walk", "seasonal_naive")
N_BOOT = 1000
QCOLS = ["q05", "q25", "q50", "q75", "q95"]


def precision_interval(om):
    vals = om.set_index("province").precision
    provinces = om.province.to_numpy()
    rng = np.random.RandomState(0)
    boot = [np.nanmean(vals.reindex(rng.choice(provinces, size=len(provinces), replace=True)).to_numpy())
            for _ in range(N_BOOT)]
    return np.nanpercentile(boot, [2.5, 97.5])


def run_from_one(acceptable_by_h):
    n = 0
    for h in config.HORIZONS:
        if bool(acceptable_by_h.get(h, False)):
            n = h
        else:
            break
    return n


def no_history_quantiles(h, holdout):
    d = pd.read_parquet(config.MODELS_DIR / f"predictions_h{h}.parquet")
    d = d[(d.split == "holdout") & (d.seed.fillna(-1) == -1)].copy()
    d["week_start"] = pd.to_datetime(d.week_start)
    key = pd.MultiIndex.from_arrays([holdout["province"].to_numpy(), pd.to_datetime(holdout["week_start"]).to_numpy()])
    return {m: d[d.model == m].set_index(["province", "week_start"]).reindex(key)[QCOLS].to_numpy(float)
            for m in NO_HISTORY}


def by_scale(thr):
    rows = []
    for h in config.HORIZONS:
        d = pd.read_parquet(config.MODELS_DIR / f"predictions_h{h}.parquet")
        stores = {"all_province": d[(d.model == config.DEPLOYED_MODEL) & (d.split == "holdout") & (d.seed.fillna(-1) == -1)],
                  "health_region": pd.read_parquet(config.MODELS_DIR / f"scope_region_h{h}.parquet"),
                  "per_province": pd.read_parquet(config.MODELS_DIR / f"scope_perprov_h{h}.parquet")}
        for scale, s in stores.items():
            om = metrics.outbreak_metrics(s, thr)
            limit = s.province.map(thr)
            alert, above = s.y_pred > limit, s.y_true > limit
            rows.append({"scale": scale, "horizon": h,
                         "mae": float((s.y_true - s.y_pred).abs().groupby(s.province).mean().mean()),
                         "precision": float(np.nanmean(om.precision)),
                         "sensitivity": float(np.nanmean(om.sensitivity)),
                         "alerts_correct": int((alert & above).sum()), "alerts_false": int((alert & ~above).sum()),
                         "weeks_above": int(above.sum())})
    out = pd.DataFrame(rows)
    published = pd.read_csv(config.MODELS_DIR / "scope_region_summary.csv").set_index("horizon")
    for scale, col in (("all_province", "allprov_mae"), ("health_region", "region_mae"), ("per_province", "perprov_mae")):
        mine = out[out.scale == scale].set_index("horizon").mae
        assert np.allclose(mine, published[col].loc[mine.index], atol=1e-9), f"{scale} does not reproduce scope_region_summary.csv"
    out["precision_run"] = out.scale.map({k: run_from_one(g.set_index("horizon").precision >= PRECISION_FLOOR)
                                          for k, g in out.groupby("scale")})
    return out


def main():
    panel = data.load_panel()
    tr = panel[data.temporal_train_mask(panel).to_numpy()]
    thr = metrics.outbreak_threshold(tr[["province", "y"]])
    grid = pd.read_csv(config.MODELS_DIR / "phase6_depth_13_models_by_horizon.csv")

    rows = []
    for h in config.HORIZONS:
        _, holdout, _ = run_phase3.prepare(h)
        y = holdout["y"].to_numpy(float)
        weeks = pd.to_datetime(holdout["week_start"]).to_numpy()
        provinces = holdout["province"].to_numpy()
        fixed = no_history_quantiles(h, holdout)
        for depth in config.DEPTHS_YEARS:
            q = {m: np.load(DEPTH_WORK / f"q_{m}_h{h}_d{depth}.npy") for m in FROM_DEPTH_STORE}
            q.update(fixed)
            for ensemble, members in ENSEMBLES.items():
                q[ensemble] = np.sort(np.median(np.stack([q[m] for m in members]), axis=0), axis=1)
            loss = pd.DataFrame({m: pd.Series(metrics.wis(y, q[m]), index=weeks).groupby(level=0).mean()
                                 for m in q}).dropna()
            mcs, _, _ = metrics.model_confidence_set(loss.to_numpy(), list(loss.columns), alpha=0.10, seed=h)
            for m in q:
                om = metrics.outbreak_metrics(pd.DataFrame({"province": provinces, "week_start": weeks,
                                                            "y_true": y, "y_pred": q[m][:, 2]}), thr)
                lo, hi = precision_interval(om) if m == config.DEPLOYED_MODEL else (np.nan, np.nan)
                rows.append({"model": m, "depth_years": depth, "horizon": h,
                             "mae": float(np.abs(y - q[m][:, 2]).mean()),
                             "precision": float(np.nanmean(om.precision)),
                             "precision_lo": float(lo), "precision_hi": float(hi),
                             "sensitivity": float(np.nanmean(om.sensitivity)),
                             "in_mcs_90": m in mcs})
        print(f"  h{h}: {len(config.DEPTHS_YEARS)} windows scored", flush=True)

    out = pd.DataFrame(rows).sort_values(["model", "depth_years", "horizon"]).reset_index(drop=True)
    check = out.merge(grid[["model", "depth_years", "horizon", "mae"]], on=["model", "depth_years", "horizon"],
                      suffixes=("", "_grid"), validate="1:1")
    assert len(check) == len(grid) and np.allclose(check.mae, check.mae_grid, atol=1e-9), \
        "the window forecasts do not reproduce phase6_depth_13_models_by_horizon.csv"
    hc = pd.read_csv(config.MODELS_DIR / "horizon_choice.csv").set_index("horizon").precision
    mine = out[(out.model == config.DEPLOYED_MODEL) & (out.depth_years == 8)].set_index("horizon").precision
    assert np.allclose(mine.loc[2:], hc.loc[2:], atol=1e-9), \
        "the deployed model's 8-year precision does not reproduce horizon_choice.csv at h >= 2"

    best = out.groupby(["model", "horizon"]).mae.transform("min")
    out["excess_mae"] = out.mae / best - 1
    out["usable"] = out.excess_mae <= KNEE_TOL
    out["acceptable"] = out.in_mcs_90 & (out.precision >= PRECISION_FLOOR)
    h_max = {k: run_from_one(g.set_index("horizon").acceptable) for k, g in out.groupby(["model", "depth_years"])}
    out["h_max_at_window"] = [h_max[k] for k in zip(out.model, out.depth_years)]
    out.to_csv(config.MODELS_DIR / "horizon_by_window.csv", index=False)

    rf = out[out.model == config.DEPLOYED_MODEL]
    print(f"\n{config.DEPLOYED_MODEL} in the 90% set at {int(rf.in_mcs_90.sum())} of {len(rf)} window-horizon cells")
    print(f"longest acceptable horizon by window: {rf.groupby('depth_years').h_max_at_window.first().to_dict()}")

    scale = by_scale(thr)
    scale.to_csv(config.MODELS_DIR / "horizon_by_scale.csv", index=False)
    print(f"precision run by scale: {scale.groupby('scale').precision_run.first().to_dict()}")


if __name__ == "__main__":
    main()
