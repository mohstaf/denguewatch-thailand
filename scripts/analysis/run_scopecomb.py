import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import json
import time
import numpy as np
import pandas as pd
from src import models, config, metrics, run_phase3

WORK = config.MODELS_DIR / "phase3_work"
DM = "random_forest"
H = 1
Q50 = models.QUANTILE_LEVELS.index(0.50)
QL = ["q05", "q25", "q50", "q75", "q95"]


def load_params():
    return json.loads((WORK / f"tune_{DM}_h{H}.json").read_text())["params"]


def per_province_oof_and_holdout(params):
    train, holdout, feats = run_phase3.prepare(H)
    oof, ho = [], []
    for prov, gtr in train.groupby("province"):
        gho = holdout[holdout.province == prov]
        if len(gho) == 0 or len(gtr) < 60:
            continue
        for tri, vai in models.folds_for_horizon(gtr["week_start"], H):
            if len(tri) < 30 or len(vai) == 0:
                continue
            m = models.RandomForestModel(H, "log1p", params).fit(gtr.iloc[tri], feats)
            q = m.predict_quantiles(gtr.iloc[vai], feats)
            v = gtr.iloc[vai]
            oof.append(pd.DataFrame({"province": v["province"].to_numpy(), "week_start": v["week_start"].to_numpy(),
                                     "y": v["y"].to_numpy(float), "pp_q50": q[:, Q50]}))
        gtr_p = models.purge_for_holdout(gtr, holdout, H)
        m = models.RandomForestModel(H, "log1p", params).fit(gtr_p, feats)
        q = m.predict_quantiles(gho, feats)
        f = pd.DataFrame(q, columns=[f"pp_{c}" for c in QL])
        f["province"] = gho["province"].to_numpy(); f["week_start"] = gho["week_start"].to_numpy()
        f["y"] = gho["y"].to_numpy(float)
        ho.append(f)
    return pd.concat(oof, ignore_index=True), pd.concat(ho, ignore_index=True)


def main():
    t0 = time.time()
    params = load_params()
    ap = pd.read_parquet(config.MODELS_DIR / f"predictions_h{H}.parquet")
    ap = ap[(ap.model == DM) & (ap.seed.fillna(-1) == -1)]
    ap_oof = ap[ap.split == "oof"][["province", "week_start", "y_true", "q50"]].rename(
        columns={"y_true": "y", "q50": "ap_q50"})
    ap_ho = ap[ap.split == "holdout"][["province", "week_start", "y_true"] + QL].rename(
        columns={"y_true": "y", **{c: f"ap_{c}" for c in QL}})

    print("fitting per-province random forests, out-of-fold and test period ...", flush=True)
    pp_oof, pp_ho = per_province_oof_and_holdout(params)

    o = ap_oof.merge(pp_oof.drop(columns=["y"]), on=["province", "week_start"], how="inner")
    crit = o.groupby("province").apply(
        lambda g: pd.Series({"ap_mae": float(np.abs(g["y"] - g["ap_q50"]).mean()),
                             "pp_mae": float(np.abs(g["y"] - g["pp_q50"]).mean()),
                             "ap_resid": float((g["y"] - g["ap_q50"]).mean())}),
        include_groups=False).reset_index()

    H0 = ap_ho.merge(pp_ho.drop(columns=["y"]), on=["province", "week_start"], how="inner").merge(
        crit, on="province", how="left").dropna(subset=["ap_mae", "pp_mae"])
    yt = H0["y"].to_numpy(float)
    apQ = H0[[f"ap_{c}" for c in QL]].to_numpy(float)
    ppQ = H0[[f"pp_{c}" for c in QL]].to_numpy(float)
    use_pp = (H0["pp_mae"] < H0["ap_mae"]).to_numpy()
    w_pp = (1.0 / H0["pp_mae"]) / (1.0 / H0["pp_mae"] + 1.0 / H0["ap_mae"])
    w_pp = w_pp.to_numpy()[:, None]

    combos = {
        "all_province (pure)": apQ,
        "per_province (pure)": ppQ,
        "A: per-province selection": np.where(use_pp[:, None], ppQ, apQ),
        "B: validation-weighted blend": np.sort(w_pp * ppQ + (1 - w_pp) * apQ, axis=1),
        "C: all-province + residual": np.sort(apQ + H0["ap_resid"].to_numpy()[:, None], axis=1),
    }
    rows = []
    for name, Q in combos.items():
        d = pd.DataFrame({"province": H0["province"], "ae": np.abs(yt - Q[:, Q50]),
                          "wis": metrics.wis(yt, Q)})
        g = d.groupby("province").mean()
        rows.append({"method": name, "macro_MAE": g.ae.mean(), "macro_WIS": g.wis.mean(),
                     "provinces_using_per_province": int(use_pp.sum()) if name.startswith("A") else ""})
    out = pd.DataFrame(rows)
    out.to_csv(config.MODELS_DIR / "scope_combinations_h1.csv", index=False)
    print("\nscope combinations (h=1 test period, macro-mean over provinces)")
    print(out.to_string(index=False))
    print(f"\n  per-province selection picks per-province for {int(use_pp.sum())}/{H0.province.nunique()} "
          f"province-weeks; {(H0['pp_mae'] < H0['ap_mae']).groupby(H0.province).first().sum():.0f}/77 provinces")
    print(f"done in {(time.time()-t0)/60:.1f} min; wrote models/scope_combinations_h1.csv")


if __name__ == "__main__":
    main()
