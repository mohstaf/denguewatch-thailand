import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import argparse
import json
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from src import config, data, metrics, run_phase3

SEEDS = [config.SEED, config.SEED + 1, config.SEED + 2, config.SEED + 3, config.SEED + 4]
ARMS = ["lstm", "ann"]
QCOLS = ["q05", "q25", "q50", "q75", "q95"]


def run_arm_seeded(name, horizon, seed):
    W = run_phase3.WORK
    nn_panel, feat_cols, static_cols, folds_ws, train_ws_all, holdout_ws = run_phase3.prep_nn_panel(horizon)
    panel_path = W / f"nn_panel_{name}_h{horizon}_s{seed}.parquet"
    nn_panel.to_parquet(panel_path, index=False)
    hyper = dict(run_phase3.NN_HYPER); hyper["seed"] = int(seed)
    job = dict(arch=name, horizon=horizon, panel_parquet=str(panel_path),
               feature_cols=feat_cols, static_cols=static_cols, folds=folds_ws,
               train_ws_all=train_ws_all, holdout_ws=holdout_ws,
               pred_cap=float(config.PRED_CAP), val_weeks=int(config.VAL_WEEKS),
               embargo=int(config.EMBARGO_WEEKS + horizon - 1),
               out_parquet=str(W / f"nn_out_{name}_h{horizon}_s{seed}.parquet"), **hyper)
    job_path = W / f"nn_job_{name}_h{horizon}_s{seed}.json"
    job_path.write_text(json.dumps(job))
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_THREADING_LAYER="GNU", KMP_DUPLICATE_LIB_OK="TRUE")
    with open(W / f"nn_{name}_h{horizon}_s{seed}.log", "w") as lf:
        subprocess.run([sys.executable, "-m", "src.nn_trainer", "--config", str(job_path)],
                       env=env, check=True, stdout=lf, stderr=subprocess.STDOUT, cwd=str(run_phase3.ROOT))
    pred = pd.read_parquet(job["out_parquet"])
    code = data.load_panel().groupby("province")["province_code"].first()
    pred["province_code"] = pred["province"].map(code)
    panel_path.unlink(missing_ok=True)
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None, help="run ONE seed (for parallel workers)")
    ap.add_argument("--merge", action="store_true", help="merge the per-seed shards and summarise")
    ap.add_argument("--assess", action="store_true", help="what the spread means for the result")
    ap.add_argument("--stability", action="store_true", help="seed sensitivity of the MCS and DM tests")
    a = ap.parse_args()
    if a.merge:
        merge_shards()
        assess_seeds()
        return seed_stability()
    if a.assess:
        return assess_seeds()
    if a.stability:
        return seed_stability()
    t0 = time.time()
    rows = []
    for seed in ([a.seed] if a.seed is not None else SEEDS):
        for arm in ARMS:
            for h in config.HORIZONS:
                pred = run_arm_seeded(arm, h, int(seed))
                ho = pred[pred.split == "holdout"].copy()
                if not len(ho):
                    continue
                ho["arm"], ho["run_seed"], ho["horizon"] = arm, int(seed), h
                rows.append(ho)
                print(f"  seed {seed} {arm} h{h}: {len(ho)} rows ({(time.time()-t0)/60:.1f} min)", flush=True)

    allp = pd.concat(rows, ignore_index=True)
    tag = f"_s{a.seed}" if a.seed is not None else ""
    allp.to_parquet(config.MODELS_DIR / f"nn_seeds_predictions{tag}.parquet", index=False)
    if a.seed is not None:
        print(f"seed {a.seed} done in {(time.time()-t0)/60:.1f} min")
        return
    summarise(allp)


def merge_shards():
    import glob
    shards = sorted(glob.glob(str(config.MODELS_DIR / "nn_seeds_predictions_s*.parquet")))
    allp = pd.concat([pd.read_parquet(s) for s in shards], ignore_index=True)
    allp.to_parquet(config.MODELS_DIR / "nn_seeds_predictions.parquet", index=False)
    print(f"merged {len(shards)} seed shards into {len(allp)} rows")
    summarise(allp)


def summarise(allp):
    recs = []
    for (arm, h, seed), g in allp.groupby(["arm", "horizon", "run_seed"]):
        yt = g.y_true.to_numpy(float)
        recs.append({"arm": arm, "horizon": h, "run_seed": seed,
                     "wis": float(metrics.wis(yt, g[QCOLS].to_numpy(float)).mean()),
                     "mae": float(np.abs(yt - g.y_pred.to_numpy(float)).mean())})
    per = pd.DataFrame(recs)
    summ = per.groupby(["arm", "horizon"]).agg(
        wis_mean=("wis", "mean"), wis_sd=("wis", "std"),
        mae_mean=("mae", "mean"), mae_sd=("mae", "std"), n_seeds=("wis", "size")).reset_index()
    summ.to_csv(config.MODELS_DIR / "nn_seeds_summary.csv", index=False)

    print("\nneural networks across seeds (test period, mean ± SD)")
    for arm in ARMS:
        s = summ[summ.arm == arm]
        print(f"  {arm}: pooled WIS {s.wis_mean.mean():.3f} ± {s.wis_sd.mean():.3f} "
              f"(mean SD across horizons); worst-horizon SD {s.wis_sd.max():.3f}")
    print("\nsummary written")


MLDL_PROB = ["random_forest", "quantile_lgbm", "lstm", "ann"]
ALL_PROB = ["nb_glm", "random_forest", "quantile_lgbm", "lstm", "ann", "bayes"]
KEYS = ["province", "week_start"]


def mean_wis(y, q):
    return float(metrics.wis(np.asarray(y, float), np.asarray(q, float)).mean())


def assess_seeds():
    allp = pd.read_parquet(config.MODELS_DIR / "nn_seeds_predictions.parquet")
    seeds = sorted(allp.run_seed.unique())
    rows, ens_rows = [], []
    for h in config.HORIZONS:
        ho = pd.read_parquet(config.MODELS_DIR / f"predictions_h{h}.parquet").query("split == 'holdout'")
        stored = {m: g.set_index(KEYS).sort_index() for m, g in ho.groupby("model")}
        stored = {m: g for m, g in stored.items() if not g[QCOLS].isna().all().all()}
        ref = stored["random_forest"].index
        yt = stored["random_forest"].y_true.to_numpy(float)
        wis_stored = {m: mean_wis(g.y_true, g[QCOLS]) for m, g in stored.items()}

        per_seed = {}
        for a in ARMS:
            per_seed[a] = {s: mean_wis(g.y_true, g[QCOLS]) for s, g in
                           allp[(allp.arm == a) & (allp.horizon == h)].groupby("run_seed")}
        for name, comps in [("ens_mldl", MLDL_PROB), ("ens_all", ALL_PROB)]:
            per_seed[name] = {}
            for s in seeds:
                sm = {a: allp[(allp.arm == a) & (allp.horizon == h) & (allp.run_seed == s)]
                      .set_index(KEYS).sort_index() for a in ARMS}
                stack = np.stack([(sm[a] if a in sm else stored[a]).reindex(ref)[QCOLS].to_numpy(float)
                                  for a in comps], 0)
                per_seed[name][s] = mean_wis(yt, np.sort(np.median(stack, 0), axis=1))
                ens_rows.append({"horizon": h, "seed": s, "model": name, "wis": per_seed[name][s]})

        best = dict(wis_stored)
        for k, v in per_seed.items():
            best[k] = min(v.values())
        w_stored, w_best = min(wis_stored, key=wis_stored.get), min(best, key=best.get)
        rf = wis_stored["random_forest"]
        for k, v in per_seed.items():
            vals = np.array(list(v.values()), float)
            rows.append({
                "horizon": h, "model": k, "rf_wis": rf,
                "wis_stored": wis_stored.get(k, np.nan), "wis_mean": vals.mean(),
                "wis_sd": vals.std(ddof=1), "wis_min": vals.min(), "wis_max": vals.max(),
                "n_seeds": len(vals), "seeds_beating_rf": int((vals < rf).sum()),
                "winner_stored": w_stored, "winner_best_seed": w_best,
                "winner_would_flip": bool(w_best != w_stored)})
    A = pd.DataFrame(rows)
    A.to_csv(config.MODELS_DIR / "nn_seeds_assessment.csv", index=False)
    pd.DataFrame(ens_rows).to_csv(config.MODELS_DIR / "nn_seeds_ensembles.csv", index=False)

    print("\nneural network seeds against the deployed model")
    for k in ARMS + ["ens_mldl", "ens_all"]:
        d = A[A.model == k]
        print(f"  {k:>9}: pooled WIS {d.wis_mean.mean():6.3f}  mean SD {d.wis_sd.mean():5.3f}"
              f"  worst-horizon SD {d.wis_sd.max():5.3f}")
    nb = A[A.model.isin(ARMS)]
    print(f"\n  the deployed random forest beats the neural networks in "
          f"{int((nb.n_seeds - nb.seeds_beating_rf).sum())}/{int(nb.n_seeds.sum())} seed x horizon"
          f" comparisons")
    flip = sorted(int(h) for h in A[A.winner_would_flip].horizon.unique())
    print(f"  best model changes with the seed at horizons: {flip or 'none'}")
    print(f"  of the deployed horizons {tuple(config.DEPLOYED_HORIZONS)}: "
          f"{[h for h in flip if h in config.DEPLOYED_HORIZONS] or 'none'}")
    print("\nassessment written to models/nn_seeds_assessment.csv")


DM_MODELS = ["ens_mldl", "random_forest", "quantile_lgbm", "lightgbm", "xgboost", "lstm", "nb_glm"]
DM_H = 4


def seed_frames(h, seed, allp, base, ref):
    sm = {a: allp[(allp.arm == a) & (allp.horizon == h) & (allp.run_seed == seed)]
          .set_index(KEYS).sort_index() for a in ARMS}
    Q = {m: (sm[m].reindex(ref)[QCOLS].to_numpy(float) if m in sm
             else g.reindex(ref)[QCOLS].to_numpy(float)) for m, g in base.items()}
    for name, comps in [("ens_mldl", MLDL_PROB), ("ens_all", ALL_PROB)]:
        if name in Q:
            Q[name] = np.sort(np.median(np.stack([Q[a] for a in comps], 0), 0), axis=1)
    return Q


def seed_stability():
    allp = pd.read_parquet(config.MODELS_DIR / "nn_seeds_predictions.parquet")
    seeds = sorted(int(s) for s in allp.run_seed.unique())
    mcs_rows, dm_rows = [], []
    for h in config.HORIZONS:
        d = pd.read_parquet(config.MODELS_DIR / f"predictions_h{h}.parquet")
        d = d[(d.split == "holdout") & (d.seed.fillna(-1) == -1)]
        base = {m: g.set_index(KEYS).sort_index() for m, g in d.groupby("model")}
        ref = base["random_forest"].index
        yt = base["random_forest"].y_true.to_numpy(float)
        wk = ref.get_level_values("week_start")
        for seed in seeds:
            Q = seed_frames(h, seed, allp, base, ref)
            L = pd.DataFrame({m: pd.Series(metrics.wis(yt, Q[m]), index=wk).groupby(level=0).mean()
                              for m in sorted(Q)}).dropna()
            mcs, _, _ = metrics.model_confidence_set(L.to_numpy(), list(L.columns), alpha=0.10, seed=h)
            mcs_rows.append({"horizon": h, "seed": seed, "n": len(mcs),
                             "survivors": "|".join(sorted(mcs))})
            if h == DM_H:
                wl = {m: pd.Series(metrics.wis(yt, Q[m]), index=wk).groupby(level=0).mean()
                      for m in DM_MODELS}
                n = len(DM_MODELS)
                P = np.full((n, n), np.nan)
                for i in range(n):
                    for j in range(n):
                        if i != j:
                            P[i, j] = metrics.diebold_mariano(
                                wl[DM_MODELS[i]].to_numpy(float),
                                wl[DM_MODELS[j]].to_numpy(float), horizon=h)[1]
                iu, ju = np.triu_indices(n, k=1)
                padj = metrics.benjamini_hochberg(P[iu, ju])
                for k, (i, j) in enumerate(zip(iu, ju)):
                    dm_rows.append({"seed": seed, "a": DM_MODELS[i], "b": DM_MODELS[j],
                                    "p_adj": float(padj[k]), "significant": bool(padj[k] < 0.05)})
    M = pd.DataFrame(mcs_rows); D = pd.DataFrame(dm_rows)

    F = pd.read_csv(config.MODELS_DIR / "mcs_by_horizon.csv")
    bad = [h for h in config.HORIZONS
           if set(F[(F.horizon == h) & (F.in_mcs_90)].model)
           != set(M[(M.horizon == h) & (M.seed == config.SEED)].survivors.iloc[0].split("|"))]
    assert not bad, f"seed {config.SEED} does not reproduce the stored MCS at horizons {bad}"
    FP = pd.read_csv(config.MODELS_DIR / "phase4_dm_padj_h4.csv", index_col=0)
    d42 = D[D.seed == config.SEED]
    bad = [(r.a, r.b) for r in d42.itertuples() if not np.isclose(FP.loc[r.a, r.b], r.p_adj, atol=1e-9)]
    assert not bad, f"seed {config.SEED} does not reproduce the stored DM p-values for {bad}"
    print(f"validated: seed {config.SEED} reproduces the stored MCS and DM")

    M.to_csv(config.MODELS_DIR / "nn_seeds_mcs.csv", index=False)
    D.to_csv(config.MODELS_DIR / "nn_seeds_dm_h4.csv", index=False)

    sets = M.assign(s=M.survivors.str.split("|").apply(set))
    print("\nstatistical results by neural network seed")
    varies = sorted(int(h) for h in config.HORIZONS
                    if M[M.horizon == h].survivors.nunique() > 1)
    print(f"  MCS: composition changes with the seed at {len(varies)}/13 horizons {varies}")
    for m in ["random_forest", "ens_mldl"]:
        inn = sets.s.apply(lambda s: m in s)
        print(f"       {m} in the MCS at {int(inn.sum())}/{len(sets)} seed x horizon")
    flip = D.groupby(["a", "b"]).significant.nunique()
    fl = [f"{a} vs {b}" for (a, b), v in flip.items() if v > 1]
    print(f"  DM h={DM_H}: significance changes at {len(fl)}/{len(flip)} pairs")
    for f in fl:
        print(f"       {f}")
    seedfree = [f"{a} vs {b}" for (a, b), v in flip.items()
                if v == 1 and not ({a, b} & {"lstm", "ann", "ens_mldl", "ens_all"})]
    print(f"       all {len(seedfree)} pairs with no seed-dependent member are stable")
    print("\nstability written to nn_seeds_mcs.csv, nn_seeds_dm_h4.csv")


if __name__ == "__main__":
    main()
