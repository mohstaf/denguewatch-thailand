import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import json
import time
import numpy as np
import pandas as pd
from src import models, config, run_phase3, metrics

WORK = config.MODELS_DIR / "phase3_work"


def main():
    t0 = time.time()
    dm = config.DEPLOYED_MODEL
    assert dm == "random_forest", f"this analysis is written for the deployed random forest; got {dm}"
    rng = np.random.default_rng(config.SEED)
    per_depth = {D: [] for D in config.DEPTHS_YEARS}
    per_depth_week = {D: [] for D in config.DEPTHS_YEARS}
    cov = {D: [] for D in config.DEPTHS_YEARS}
    by_h = []

    for h in config.HORIZONS:
        train, holdout, feats = run_phase3.prepare(h)
        train_ho = models.purge_for_holdout(train, holdout, h)
        params = json.loads((WORK / f"tune_random_forest_h{h}.json").read_text())["params"]
        hmin = pd.to_datetime(pd.Series(holdout["week_start"])).min()
        tw = pd.to_datetime(train_ho["week_start"])
        yt = holdout["y"].to_numpy(float)
        for D in config.DEPTHS_YEARS:
            depth_train = train_ho[(tw >= hmin - pd.Timedelta(weeks=52 * D)).to_numpy()]
            m = models.RandomForestModel(h, "log1p", params).fit(depth_train, feats)
            q = m.predict_quantiles(holdout, feats)
            w = metrics.wis(yt, q)
            in50 = (yt >= q[:, 1]) & (yt <= q[:, 3])
            in90 = (yt >= q[:, 0]) & (yt <= q[:, 4])
            per_depth[D].append(w)
            per_depth_week[D].append(pd.to_datetime(pd.Series(holdout["week_start"])).to_numpy())
            cov[D].append(np.column_stack([in50, in90]))
            by_h.append({"depth_years": D, "horizon": h, "wis": float(w.mean()),
                         "cov50": float(in50.mean() * 100), "cov90": float(in90.mean() * 100),
                         "n": int(w.size), "n_train": int(len(depth_train))})
        print(f"  h{h}: window WIS fits done ({(time.time()-t0)/60:.1f} min)", flush=True)

    pd.DataFrame(by_h).to_csv(config.MODELS_DIR / "phase6_depth_wis_by_horizon.csv", index=False)

    BLOCK_WEEKS, N_BOOT = 10, 2000
    err = {D: np.concatenate(per_depth[D]) for D in config.DEPTHS_YEARS}
    wks = {D: np.concatenate(per_depth_week[D]) for D in config.DEPTHS_YEARS}
    weeks = np.unique(wks[config.DEPTHS_YEARS[0]]); T = len(weeks)
    widx = {D: {w: np.flatnonzero(wks[D] == w) for w in weeks} for D in config.DEPTHS_YEARS}
    nb = int(np.ceil(T / BLOCK_WEEKS))
    draws = []
    for _ in range(N_BOOT):
        st = rng.integers(0, T - BLOCK_WEEKS + 1, size=nb)
        draws.append(weeks[np.concatenate([np.arange(s, s + BLOCK_WEEKS) for s in st])[:T]])

    def mean_wis(D, wsel):
        return float(np.concatenate([err[D][widx[D][w]] for w in wsel]).mean())

    rows = []
    for D in config.DEPTHS_YEARS:
        a = err[D]; c = np.vstack(cov[D])
        boot = np.array([mean_wis(D, w) for w in draws])
        rows.append({"depth_years": D, "wis": float(a.mean()), "se": float(boot.std()),
                     "cov50": float(c[:, 0].mean() * 100), "cov90": float(c[:, 1].mean() * 100),
                     "n": int(a.size)})
    df = pd.DataFrame(rows)
    best_i = int(df.wis.idxmin()); best_D = int(df.depth_years.iloc[best_i])
    pr = []
    for D in config.DEPTHS_YEARS:
        diffs = np.array([mean_wis(D, w) - mean_wis(best_D, w) for w in draws])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        pr.append({"depth_years": D, "diff_vs_best": float(df.wis[df.depth_years == D].iloc[0] - df.wis.iloc[best_i]),
                   "diff_lo": float(lo), "diff_hi": float(hi), "tied_with_best": bool(lo <= 0 <= hi)})
    df = df.merge(pd.DataFrame(pr), on="depth_years")
    recommended = int(df[df.tied_with_best].depth_years.min())
    df["recommended"] = df.depth_years == recommended
    df.to_csv(config.MODELS_DIR / "phase6_depth_wis.csv", index=False)

    print("\ndata depth vs WIS (pooled over horizons; test period)")
    print(df.to_string(index=False))
    print(f"\nbest window = {int(df.depth_years.iloc[best_i])} yr (WIS {df.wis.iloc[best_i]:.3f}); "
          f"shortest window whose paired difference from the best covers 0 = {recommended} yr")
    mae = pd.read_csv(config.MODELS_DIR / "phase6_depth_mae.csv")
    print(f"  MAE curve recommended {int(mae.loc[mae.recommended, 'depth_years'].iloc[0])} yr "
          f"and the two measures {'agree' if recommended == int(mae.loc[mae.recommended,'depth_years'].iloc[0]) else 'disagree'}")
    print(f"\ndone in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
