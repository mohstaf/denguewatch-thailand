import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import numpy as np
import pandas as pd
from src import config, data, metrics
from scripts.analysis.run_depth_13_models import MODEL_META

PRECISION_FLOOR = 0.50
KNEE_TOL = 0.05
ORDER = ["random_forest", "ens_mldl", "ens_all", "quantile_lgbm", "lightgbm", "xgboost", "lstm",
         "ann", "bayes", "nb_glm", "seasonal_median", "random_walk", "seasonal_naive"]


def precision_by_model_horizon(thr):
    rows = []
    for h in config.HORIZONS:
        d = pd.read_parquet(config.MODELS_DIR / f"predictions_h{h}.parquet")
        d = d[(d.split == "holdout") & (d.seed.fillna(-1) == -1)]
        for m, g in d.groupby("model"):
            om = metrics.outbreak_metrics(g, thr)
            rows.append({"model": m, "horizon": h, "precision": float(np.nanmean(om.precision)),
                         "sensitivity": float(np.nanmean(om.sensitivity))})
    return pd.DataFrame(rows)


def window_at(grid, model, h):
    g = grid[(grid.model == model) & (grid.horizon == h)].sort_values("depth_years")
    if g.empty:
        return np.nan
    best = g.mae.min()
    return int(g[g.mae <= (1 + KNEE_TOL) * best].depth_years.min())


def main():
    panel = data.load_panel()
    tr = panel[data.temporal_train_mask(panel).to_numpy()]
    thr = metrics.outbreak_threshold(tr[["province", "y"]])

    prec = precision_by_model_horizon(thr)
    mcs = pd.read_csv(config.MODELS_DIR / "mcs_by_horizon.csv")[["model", "horizon", "in_mcs_90"]]
    grid = pd.read_csv(config.MODELS_DIR / "phase6_depth_13_models_by_horizon.csv")
    tie = pd.read_csv(config.MODELS_DIR / "phase6_depth_13_models_tie.csv").drop_duplicates("model").set_index("model")
    wis = pd.read_csv(config.MODELS_DIR / "phase4_wis_matrix.csv", index_col=0).mean(axis=1)

    g = prec.merge(mcs, on=["model", "horizon"], how="left")
    g["in_mcs_90"] = g.in_mcs_90.fillna(False).astype(bool)
    g["precision_ok"] = g.precision >= PRECISION_FLOOR
    g["acceptable"] = g.in_mcs_90 & g.precision_ok
    g = g.sort_values(["model", "horizon"])
    g.to_csv(config.MODELS_DIR / "optimum_by_model_horizon.csv", index=False)

    hc = pd.read_csv(config.MODELS_DIR / "horizon_choice.csv").set_index("horizon")
    mine = g[g.model == config.DEPLOYED_MODEL].set_index("horizon")
    assert np.allclose(mine.precision.reindex(hc.index), hc.precision, atol=1e-9), \
        "deployed-model precision by horizon does not reproduce horizon_choice.csv"

    def run_from_one(mask_by_h):
        n = 0
        for h in config.HORIZONS:
            if bool(mask_by_h.get(h, False)):
                n = h
            else:
                break
        return n

    rows = []
    for m in ORDER:
        s = g[g.model == m].set_index("horizon")
        if s.empty:
            continue
        hstar = run_from_one(s.acceptable)
        rows.append({
            "model": m, "display_name": MODEL_META[m][0], "family": MODEL_META[m][1],
            "probabilistic": MODEL_META[m][2],
            "horizons_in_mcs": int(s.in_mcs_90.sum()),
            "precision_ok_to": run_from_one(s.precision_ok),
            "longest_acceptable_horizon": hstar,
            "window_at_optimum_years": window_at(grid, m, hstar) if hstar else np.nan,
            "window_pooled_years": int(tie.loc[m, "mae_knee5"]) if m in tie.index else np.nan,
            "pooled_wis": float(wis.get(m, np.nan)),
        })
    out = pd.DataFrame(rows)
    out["_w"] = out.window_at_optimum_years.fillna(99)
    out = out.sort_values(["_w", "longest_acceptable_horizon", "pooled_wis"],
                          ascending=[True, False, True]).drop(columns="_w").reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    out["overall_optimum"] = out["rank"] == 1
    out.to_csv(config.MODELS_DIR / "optimum_by_model.csv", index=False)

    pd.set_option("display.width", 200)
    print("per-model optimum (test period; acceptable = in 90% MCS and alert precision >= "
          f"{PRECISION_FLOOR} at every horizon up to the longest acceptable one)")
    print(out.to_string(index=False))
    top = out.iloc[0]
    lead = out[out.longest_acceptable_horizon > 0].sort_values(
        ["longest_acceptable_horizon", "window_at_optimum_years", "pooled_wis"], ascending=[False, True, True]).iloc[0]
    out["lead_time_first_optimum"] = out.model == lead.model
    out.to_csv(config.MODELS_DIR / "optimum_by_model.csv", index=False)
    print(f"\nOVERALL OPTIMUM (shortest window, then longest acceptable horizon, then lowest WIS): {top.model} at "
          f"H* = {int(top.longest_acceptable_horizon)} weeks on {int(top.window_at_optimum_years)} years")
    print(f"lead-time-first alternative: {lead.model} at H* = {int(lead.longest_acceptable_horizon)} weeks on "
          f"{int(lead.window_at_optimum_years)} years")
    print(f"deployed: {config.DEPLOYED_MODEL} at h = {list(config.DEPLOYED_HORIZONS)}; "
          f"agrees with the rule: {top.model == config.DEPLOYED_MODEL and int(top.longest_acceptable_horizon) == max(config.DEPLOYED_HORIZONS)}")


if __name__ == "__main__":
    main()
