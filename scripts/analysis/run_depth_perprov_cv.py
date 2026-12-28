import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import argparse
import json
import time
import numpy as np
import pandas as pd
from src import models, config, run_phase3

WORK = config.MODELS_DIR / "phase3_work"
CKPT = WORK / "ppcv_ckpt"
MIN_TRAIN = 40
Q50 = models.QUANTILE_LEVELS.index(0.50)


def load_params(h, njobs):
    p = json.loads((WORK / f"tune_random_forest_h{h}.json").read_text())["params"]
    if njobs:
        p = dict(p, n_jobs=njobs)
    return p


def stage_select(horizons, njobs):
    CKPT.mkdir(parents=True, exist_ok=True)
    for h in horizons:
        out = CKPT / f"select_h{h}.parquet"
        if out.exists():
            print(f"  h{h}: select already checkpointed, skipping", flush=True)
            continue
        t0 = time.time()
        train, _, feats = run_phase3.prepare(h)
        params = load_params(h, njobs)
        rows = []
        for fi, (tri, vai) in enumerate(models.folds_for_horizon(train["week_start"], h)):
            ftr, fva = train.iloc[tri], train.iloc[vai]
            vmin = pd.to_datetime(pd.Series(fva["week_start"])).min()
            for prov, gtr in ftr.groupby("province"):
                gva = fva[fva.province == prov]
                if not len(gva):
                    continue
                gw = pd.to_datetime(gtr["week_start"])
                yv = gva["y"].to_numpy(float)
                for D in config.DEPTHS_YEARS:
                    dtr = gtr[(gw >= vmin - pd.Timedelta(weeks=52 * D)).to_numpy()]
                    if len(dtr) < MIN_TRAIN:
                        continue
                    m = models.RandomForestModel(h, "log1p", params).fit(dtr, feats)
                    e = np.abs(yv - m.predict_quantiles(gva, feats)[:, Q50])
                    rows.append({"province": prov, "horizon": h, "fold": fi, "depth_years": D,
                                 "mae": float(e.mean()), "n": int(e.size)})
        pd.DataFrame(rows).to_parquet(out, index=False)
        print(f"  h{h}: cross-validated window choice done ({(time.time()-t0)/60:.1f} min, {len(rows)} rows)", flush=True)


def stage_choose():
    missing = [h for h in config.HORIZONS if not (CKPT / f"select_h{h}.parquet").exists()]
    assert not missing, f"cannot combine the cross-validation results: select checkpoints missing for horizons {missing}"
    grid = pd.concat([pd.read_parquet(CKPT / f"select_h{h}.parquet") for h in config.HORIZONS],
                     ignore_index=True)
    grid.to_csv(config.MODELS_DIR / "phase6_depth_perprov_cv_grid.csv", index=False)

    w = grid.assign(se=grid.mae * grid.n).groupby(["province", "depth_years"]).agg(
        num=("se", "sum"), den=("n", "sum")).reset_index()
    w["cv_mae"] = w.num / w.den
    choice = w.loc[w.groupby("province").cv_mae.idxmin(), ["province", "depth_years", "cv_mae"]]
    choice = choice.rename(columns={"depth_years": "cv_selected_depth"}).reset_index(drop=True)
    choice.to_csv(config.MODELS_DIR / "phase6_depth_perprov_cv_choice.csv", index=False)
    print("\nwindows chosen by cross-validation")
    print(choice.cv_selected_depth.value_counts().sort_index().to_string())
    return choice


def comparison_arms():
    pp = pd.read_csv(config.MODELS_DIR / "phase6_depth_perprov_mae.csv")
    rec = int(pp.loc[pp.recommended, "depth_years"].iloc[0])
    best = int(pp.loc[pp.macro_mae.idxmin(), "depth_years"])
    arms = {"A: per-province CV-selected": None, f"B: global {best} yr": best}
    if rec != best:
        arms[f"C: global {rec} yr"] = rec
    return arms


def stage_score(horizons, njobs):
    CKPT.mkdir(parents=True, exist_ok=True)
    cf = config.MODELS_DIR / "phase6_depth_perprov_cv_choice.csv"
    assert cf.exists(), "run --stage choose first: the chosen per-province depths do not exist yet"
    choice = pd.read_csv(cf)
    sel = dict(zip(choice.province, choice.cv_selected_depth))
    ARMS = comparison_arms()
    for h in horizons:
        out = CKPT / f"score_h{h}.parquet"
        if out.exists():
            print(f"  h{h}: score already checkpointed, skipping", flush=True)
            continue
        t0 = time.time()
        train, holdout, feats = run_phase3.prepare(h)
        train_ho = models.purge_for_holdout(train, holdout, h)
        params = load_params(h, njobs)
        hmin = pd.to_datetime(pd.Series(holdout["week_start"])).min()
        rows = []
        for prov, gtr in train_ho.groupby("province"):
            gho = holdout[holdout.province == prov]
            if not len(gho):
                continue
            gw = pd.to_datetime(gtr["week_start"])
            yt = gho["y"].to_numpy(float)
            for arm, fixed in ARMS.items():
                D = fixed if fixed is not None else sel.get(prov)
                if D is None:
                    continue
                dtr = gtr[(gw >= hmin - pd.Timedelta(weeks=52 * D)).to_numpy()]
                if len(dtr) < MIN_TRAIN:
                    continue
                m = models.RandomForestModel(h, "log1p", params).fit(dtr, feats)
                q50 = m.predict_quantiles(gho, feats)[:, Q50]
                err = np.abs(yt - q50)
                rows.append({"arm": arm, "province": prov, "horizon": h,
                             "err_sum": float(err.sum()), "n": int(err.size)})
        pd.DataFrame(rows).to_parquet(out, index=False)
        print(f"  h{h}: test-period scoring done ({(time.time()-t0)/60:.1f} min)", flush=True)


def stage_finish():
    missing = [h for h in config.HORIZONS if not (CKPT / f"score_h{h}.parquet").exists()]
    assert not missing, f"cannot combine the comparison: score checkpoints missing for horizons {missing}"
    d = pd.concat([pd.read_parquet(CKPT / f"score_h{h}.parquet") for h in config.HORIZONS],
                  ignore_index=True)
    rng = np.random.default_rng(config.SEED)
    prov = d.groupby(["arm", "province"]).agg(s=("err_sum", "sum"), n=("n", "sum")).reset_index()
    prov["mae"] = prov.s / prov.n
    have = set(prov.arm.unique())
    stale = [a for a in comparison_arms() if a not in have]
    assert not stale, (f"comparison(s) {stale} are not in the score checkpoints (which hold {sorted(have)}); "
                       "the depth rule changed since they were built; re-run --stage score")
    rows = []
    for arm in comparison_arms():
        pm = prov.loc[prov.arm == arm, "mae"].to_numpy()
        boot = np.array([rng.choice(pm, pm.size, replace=True).mean() for _ in range(300)])
        rows.append({"arm": arm, "macro_mae": float(pm.mean()), "se": float(boot.std()),
                     "n_prov": int(pm.size)})
    arms = pd.DataFrame(rows)
    arms.to_csv(config.MODELS_DIR / "phase6_depth_perprov_cv_arms.csv", index=False)
    print("\ndata depth chosen per province, test period")
    print(arms.to_string(index=False))
    a = float(arms.loc[arms.arm.str.startswith("A"), "macro_mae"].iloc[0])
    for lab in [x[0] for x in arms.arm if not x.startswith("A")]:
        g = float(arms.loc[arms.arm.str.startswith(lab), "macro_mae"].iloc[0])
        print(f"  cross-validated windows vs {lab}: {a:.3f} vs {g:.3f}: per-province selection "
              f"{'better' if a < g else 'not better'} by {abs(a-g)/g*100:.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["select", "choose", "score", "finish", "all"])
    ap.add_argument("--horizons", default="", help="comma-separated subset; default all")
    ap.add_argument("--njobs", type=int, default=0, help="per-fit n_jobs; 0 leaves the model default (-1)")
    a = ap.parse_args()
    hs = [int(x) for x in a.horizons.split(",") if x.strip()] or list(config.HORIZONS)
    bad = [h for h in hs if h not in config.HORIZONS]
    assert not bad, f"unknown horizons {bad}"
    t0 = time.time()
    if a.stage in ("select", "all"):
        stage_select(hs, a.njobs)
    if a.stage in ("choose", "all"):
        stage_choose()
    if a.stage in ("score", "all"):
        stage_score(hs, a.njobs)
    if a.stage in ("finish", "all"):
        stage_finish()
    print(f"\nstage {a.stage} done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
