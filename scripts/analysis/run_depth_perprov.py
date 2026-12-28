import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import json
import time
import numpy as np
import pandas as pd
from src import models, config, run_phase3

WORK = config.MODELS_DIR / "phase3_work"
MIN_TRAIN = 40


def main():
    t0 = time.time()
    rng = np.random.default_rng(config.SEED)
    acc = {D: {} for D in config.DEPTHS_YEARS}
    detail = []
    for h in config.HORIZONS:
        train, holdout, feats = run_phase3.prepare(h)
        train_ho = models.purge_for_holdout(train, holdout, h)
        params = json.loads((WORK / f"tune_random_forest_h{h}.json").read_text())["params"]
        hmin = pd.to_datetime(pd.Series(holdout["week_start"])).min()
        for prov, gtr in train_ho.groupby("province"):
            gho = holdout[holdout.province == prov]
            if len(gho) == 0:
                continue
            tw = pd.to_datetime(gtr["week_start"])
            yt = gho["y"].to_numpy(float)
            for D in config.DEPTHS_YEARS:
                dtr = gtr[(tw >= hmin - pd.Timedelta(weeks=52 * D)).to_numpy()]
                if len(dtr) < MIN_TRAIN:
                    continue
                m = models.RandomForestModel(h, "log1p", params).fit(dtr, feats)
                q50 = m.predict_quantiles(gho, feats)[:, models.QUANTILE_LEVELS.index(0.50)]
                err = np.abs(yt - q50)
                err_mean_est = np.abs(yt - m.predict(gho, feats))
                acc[D].setdefault(prov, []).append(err)
                detail.append({"province": prov, "depth_years": D, "horizon": h, "mae": float(err.mean()),
                               "mae_forest_mean": float(err_mean_est.mean()),
                               "n": int(err.size), "n_train": int(len(dtr))})
        print(f"  h{h}: per-province window fits done ({(time.time()-t0)/60:.1f} min)", flush=True)

    pd.DataFrame(detail).to_csv(config.MODELS_DIR / "phase6_depth_perprov_detail.csv", index=False)

    N_BOOT = 2000
    per_prov = {D: np.array([np.concatenate(errs).mean() for errs in acc[D].values() if errs])
                for D in config.DEPTHS_YEARS}
    n_prov = min(len(v) for v in per_prov.values())
    idx_draws = [rng.integers(0, n_prov, size=n_prov) for _ in range(N_BOOT)]

    rows = []
    for D in config.DEPTHS_YEARS:
        pm = per_prov[D]
        boot = np.array([pm[i].mean() for i in idx_draws]) if len(pm) == n_prov else \
               np.array([rng.choice(pm, pm.size, replace=True).mean() for _ in range(N_BOOT)])
        rows.append({"depth_years": D, "macro_mae": float(pm.mean()), "se": float(boot.std()),
                     "n_prov": int(pm.size)})
    df = pd.DataFrame(rows)
    best_i = int(df.macro_mae.idxmin()); best_D = int(df.depth_years.iloc[best_i])
    pb = per_prov[best_D]
    pr = []
    for D in config.DEPTHS_YEARS:
        pm = per_prov[D]
        if len(pm) == n_prov == len(pb):
            diffs = np.array([pm[i].mean() - pb[i].mean() for i in idx_draws])
        else:
            diffs = np.array([rng.choice(pm, pm.size, replace=True).mean()
                           - rng.choice(pb, pb.size, replace=True).mean() for _ in range(N_BOOT)])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        pr.append({"depth_years": D, "diff_vs_best": float(pm.mean() - pb.mean()),
                   "diff_lo": float(lo), "diff_hi": float(hi), "tied_with_best": bool(lo <= 0 <= hi)})
    df = df.merge(pd.DataFrame(pr), on="depth_years")
    recommended = int(df[df.tied_with_best].depth_years.min())
    df["recommended"] = df.depth_years == recommended
    df.to_csv(config.MODELS_DIR / "phase6_depth_perprov_mae.csv", index=False)
    print("\nper-province data depth vs MAE (macro-mean over provinces; pooled over horizons; test period)")
    print(df.to_string(index=False))
    print(f"\nbest window = {int(df.depth_years.iloc[best_i])} yr (macro MAE {df.macro_mae.iloc[best_i]:.3f}); "
          f"shortest window whose paired difference from the best covers 0 = {recommended} yr")
    print(f"done in {(time.time()-t0)/60:.1f} min; wrote models/phase6_depth_perprov_mae.csv")


if __name__ == "__main__":
    main()
