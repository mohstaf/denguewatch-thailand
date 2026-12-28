import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import numpy as np
import pandas as pd
from src import models, metrics, data, config

WORK = config.MODELS_DIR / "phase3_work"
OUT = config.MODELS_DIR
QL = ["q05", "q25", "q50", "q75", "q95"]
KEYS = ["province", "week_start", "split", "fold"]
ARMS = ["seasonal_median", "random_walk", "seasonal_naive", "nb_glm", "random_forest",
        "lightgbm", "xgboost", "quantile_lgbm", "lstm", "ann", "bayes"]
MLDL_PROB = ["random_forest", "quantile_lgbm", "lstm", "ann"]
ALL_PROB = ["nb_glm", "random_forest", "quantile_lgbm", "lstm", "ann", "bayes"]
ML_ARMS = {"random_forest", "lightgbm", "xgboost", "quantile_lgbm", "lstm", "ann", "ens_mldl"}


def read_arm(arm, h):
    shard = WORK / f"arm_{arm}_h{h}.parquet"
    if shard.exists():
        return pd.read_parquet(shard)
    consolidated = config.MODELS_DIR / f"predictions_h{h}.parquet"
    if not consolidated.exists():
        raise FileNotFoundError(
            f"neither {shard.name} nor {consolidated.name} exists; re-run run_phase3.py for horizon {h}")
    d = pd.read_parquet(consolidated)
    d = d[d.model == arm]
    if not len(d):
        raise ValueError(f"{consolidated.name} contains no rows for model '{arm}'")
    return d


def build_ens(h, comps, name):
    fr = [read_arm(a, h).set_index(KEYS) for a in comps]
    ref = fr[0].index
    med = np.sort(np.median(np.stack([f.reindex(ref)[QL].to_numpy(float) for f in fr], 0), 0), axis=1)
    o = fr[0].reindex(ref).reset_index()
    for i, c in enumerate(QL):
        o[c] = med[:, i]
    o["y_pred"] = med[:, 2]
    o["model"] = name
    o["family"] = "Ensemble - deployable (ML/DL)" if name == "ens_mldl" else "Ensemble - reported (all)"
    o["target_transform"] = "median_of_quantiles"
    return o[models.PRED_COLUMNS]


def main():
    for h in config.HORIZONS:
        for name, comps in [("ens_mldl", MLDL_PROB), ("ens_all", ALL_PROB)]:
            models.write_predictions(build_ens(h, comps, name), WORK / f"arm_{name}_h{h}.parquet")
            (WORK / f"arm_{name}_h{h}.done").write_text("built by run_select")
        parts = [read_arm(a, h) for a in ARMS + ["ens_mldl", "ens_all"]]
        models.write_predictions(pd.concat(parts, ignore_index=True), OUT / f"predictions_h{h}.parquet")
    print(f"ensembles built + predictions regenerated ({len(ARMS)+2} models x {len(config.HORIZONS)} horizons)")

    panel = data.load_panel()
    tr = panel[data.temporal_train_mask(panel).to_numpy()]
    thr = metrics.outbreak_threshold(tr[["province", "y"]])

    pop = panel.set_index(["province", "week_start"])["population"]

    def frame(a, h):
        return read_arm(a, h)
    rows = []
    for a in ARMS + ["ens_mldl", "ens_all"]:
        maes, mae100k, rmses, medae, mape, r2, pear, pdev = [], [], [], [], [], [], [], []
        wiss, c50, c90, sens, spec, prec, lead = [], [], [], [], [], [], []
        for h in config.HORIZONS:
            d = frame(a, h)
            d = d[d.split == "holdout"]
            yt = d.y_true.to_numpy(float)
            Q = d[QL].to_numpy(float)
            yp = d.q50.to_numpy(float)
            popr = pop.reindex(list(zip(d["province"], d["week_start"]))).to_numpy(float)
            pm = metrics.point_metrics(yt, yp)
            maes.append(pm["MAE"]); rmses.append(pm["RMSE"]); medae.append(pm["MedAE"])
            mape.append(pm["MAPE"]); r2.append(pm["R2"]); pear.append(pm["r"])
            pdev.append(metrics.poisson_deviance(yt, yp))
            mae100k.append(np.mean(np.abs(metrics.per_100k(yt, popr) - metrics.per_100k(yp, popr))))
            wiss.append(np.mean(metrics.wis(yt, Q)))
            c50.append(np.mean((yt >= Q[:, 1]) & (yt <= Q[:, 3])))
            c90.append(np.mean((yt >= Q[:, 0]) & (yt <= Q[:, 4])))
            om = metrics.outbreak_metrics(d, thr)
            sens.append(om.sensitivity.mean()); spec.append(om.specificity.mean())
            prec.append(om.precision.mean()); lead.append(om.median_lead_wk.mean())
        rows.append({"model": a, "family": frame(a, 1).family.iloc[0],
                     "rq1_eligible": a in ML_ARMS,
                     "MAE": np.mean(maes), "MAE_per100k": np.mean(mae100k), "RMSE": np.mean(rmses),
                     "MedAE": np.mean(medae), "MAPE": np.mean(mape), "R2": np.mean(r2),
                     "PearsonR": np.mean(pear), "PoissonDev": np.mean(pdev), "WIS": np.mean(wiss),
                     "cov50": np.mean(c50), "cov90": np.mean(c90),
                     "outbreak_sens": np.nanmean(sens), "outbreak_spec": np.nanmean(spec),
                     "outbreak_prec": np.nanmean(prec), "outbreak_lead_wk": np.nanmean(lead)})
    lb = pd.DataFrame(rows).sort_values("WIS").reset_index(drop=True)
    lb.to_csv(OUT / "phase3_leaderboard.csv", index=False)

    oof_rows = []
    for m in sorted({r["model"] for r in rows}):
        w = []
        for h in config.HORIZONS:
            d = pd.read_parquet(config.MODELS_DIR / f"predictions_h{h}.parquet")
            s = d[(d.model == m) & (d.split == "oof") & (d.seed.fillna(-1) == -1)]
            if len(s):
                w.append(float(metrics.wis(s["y_true"].to_numpy(float),
                                           s[QL].to_numpy(float)).mean()))
        if w:
            oof_rows.append({"model": m, "oof_WIS": float(np.mean(w)), "n_horizons": len(w)})
    if oof_rows:
        o = pd.DataFrame(oof_rows).merge(lb[["model", "WIS"]].rename(columns={"WIS": "holdout_WIS"}),
                                         on="model", how="left")
        o["oof_rank"] = o.oof_WIS.rank().astype("Int64")
        o["holdout_rank"] = o.holdout_WIS.rank().astype("Int64")
        o.sort_values("holdout_WIS").to_csv(OUT / "selection_oof_vs_holdout.csv", index=False)
        deployed_row = o[o.model == config.DEPLOYED_MODEL]
        if len(deployed_row):
            print(f"\npost-selection check: {config.DEPLOYED_MODEL} ranks "
                  f"{int(deployed_row.oof_rank.iloc[0])} of {len(o)} on the training set and "
                  f"{int(deployed_row.holdout_rank.iloc[0])} on the test period it is reported on; "
                  f"wrote models/selection_oof_vs_holdout.csv")
    pd.set_option("display.width", 200)
    print("\nTest-period ranking (mean over 13 horizons), sorted by WIS")
    show = ["model", "MAE", "MAE_per100k", "RMSE", "MedAE", "MAPE", "R2", "PearsonR", "PoissonDev",
            "WIS", "cov50", "cov90", "outbreak_sens", "outbreak_spec", "outbreak_prec", "outbreak_lead_wk"]
    print(lb[show].to_string(index=False,
          formatters={c: (lambda x: f"{x:.2f}") for c in show if c != "model"}))

    elig = lb[lb.rq1_eligible]
    deployed = elig.iloc[0]["model"]
    print(f"\nDeployed model (eligible, best WIS): {deployed}")
    print("   (NB-GLM + Bayesian are reference standards, not deployment candidates.)")
    return deployed


if __name__ == "__main__":
    main()
