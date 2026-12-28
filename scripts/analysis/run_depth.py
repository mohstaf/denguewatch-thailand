import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import json
import numpy as np
import pandas as pd
from src import models, config, run_phase3

WORK = config.MODELS_DIR / "phase3_work"


def main():
    dm = config.DEPLOYED_MODEL
    assert dm == "random_forest", f"this analysis is written for the deployed random forest; got {dm}"
    rng = np.random.default_rng(config.SEED)
    per_depth = {D: [] for D in config.DEPTHS_YEARS}
    per_depth_meanest = {D: [] for D in config.DEPTHS_YEARS}
    per_depth_week = {D: [] for D in config.DEPTHS_YEARS}
    by_horizon = []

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
            q50 = m.predict_quantiles(holdout, feats)[:, models.QUANTILE_LEVELS.index(0.50)]
            err = np.abs(yt - q50)
            err_mean_est = np.abs(yt - m.predict(holdout, feats))
            per_depth[D].append(err)
            per_depth_meanest[D].append(err_mean_est)
            per_depth_week[D].append(pd.to_datetime(pd.Series(holdout["week_start"])).to_numpy())
            by_horizon.append({"depth_years": D, "horizon": h, "mae": float(err.mean()),
                               "mae_forest_mean": float(err_mean_est.mean()),
                               "n": int(err.size), "n_train": int(len(depth_train))})
        print(f"  h{h}: depths {list(config.DEPTHS_YEARS)} fit on "
              f"{[int((tw >= hmin - pd.Timedelta(weeks=52*D)).sum()) for D in config.DEPTHS_YEARS]} rows", flush=True)

    pd.DataFrame(by_horizon).to_csv(config.MODELS_DIR / "phase6_depth_by_horizon.csv", index=False)

    BLOCK_WEEKS = 10
    N_BOOT = 2000

    err_by_depth, wk_by_depth = {}, {}
    for D in config.DEPTHS_YEARS:
        err_by_depth[D] = np.concatenate(per_depth[D])
        wk_by_depth[D] = np.concatenate(per_depth_week[D])
    weeks = np.unique(wk_by_depth[config.DEPTHS_YEARS[0]])
    T = len(weeks)
    widx = {D: {w: np.flatnonzero(wk_by_depth[D] == w) for w in weeks} for D in config.DEPTHS_YEARS}

    def block_draws():
        nb = int(np.ceil(T / BLOCK_WEEKS))
        for _ in range(N_BOOT):
            st = rng.integers(0, T - BLOCK_WEEKS + 1, size=nb)
            yield weeks[np.concatenate([np.arange(s, s + BLOCK_WEEKS) for s in st])[:T]]

    draws = list(block_draws())

    def mean_mae(D, wsel):
        return float(np.concatenate([err_by_depth[D][widx[D][w]] for w in wsel]).mean())

    rows = []
    for D in config.DEPTHS_YEARS:
        a = err_by_depth[D]
        boot = np.array([mean_mae(D, w) for w in draws])
        rows.append({"depth_years": D, "mae": float(a.mean()), "se": float(boot.std()), "n": int(a.size),
                     "mae_forest_mean": float(np.concatenate(per_depth_meanest[D]).mean())})
    df = pd.DataFrame(rows)
    best_i = int(df.mae.idxmin())
    best_D = int(df.depth_years.iloc[best_i])

    paired = []
    for D in config.DEPTHS_YEARS:
        diffs = np.array([mean_mae(D, w) - mean_mae(best_D, w) for w in draws])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        paired.append({"depth_years": D, "diff_vs_best": float(df.mae[df.depth_years == D].iloc[0] - df.mae.iloc[best_i]),
                       "diff_lo": float(lo), "diff_hi": float(hi), "tied_with_best": bool(lo <= 0 <= hi)})
    pf = pd.DataFrame(paired)
    df = df.merge(pf, on="depth_years")
    recommended = int(df[df.tied_with_best].depth_years.min())
    df["recommended"] = df.depth_years == recommended
    df.to_csv(config.MODELS_DIR / "phase6_depth_mae.csv", index=False)
    print("\ndata depth vs MAE (pooled over horizons; test period)")
    print(df.to_string(index=False))
    print(f"\nbest window = {best_D} yr (MAE {df.mae.iloc[best_i]:.3f}); "
          f"shortest window whose paired difference from the best covers 0 = {recommended} yr")
    print(f"  week-block bootstrap, block = {BLOCK_WEEKS} weeks, {N_BOOT} draws over T = {T} weeks")


if __name__ == "__main__":
    main()
