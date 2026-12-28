import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from src import config, metrics

WORK = config.MODELS_DIR / "phase3_work"
OUT = config.MODELS_DIR
MCS_BLOCK_SWEEP = (4, 6, 8, 10, 12)
QL = ["q05", "q25", "q50", "q75", "q95"]
MLDL4 = ["random_forest", "quantile_lgbm", "lstm", "ann"]
PROB6 = ["nb_glm", "random_forest", "quantile_lgbm", "lstm", "ann", "bayes"]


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


def arm_frame(arm, h, split):
    d = read_arm(arm, h)
    d = d[d.split == split]
    return d.set_index(["province", "week_start"])[["y_true"] + QL].sort_index()


def aligned(arms, h, split):
    frames = {a: arm_frame(a, h, split) for a in arms}
    idx = None
    for f in frames.values():
        idx = f.index if idx is None else idx.intersection(f.index)
    idx = idx.sort_values()
    y = frames[arms[0]].loc[idx, "y_true"].to_numpy(float)
    Q = {a: frames[a].loc[idx, QL].to_numpy(float) for a in arms}
    return idx, y, Q


def wmean_quantiles(w, Q, arms):
    comb = sum(w[i] * Q[a] for i, a in enumerate(arms))
    return np.sort(comb, axis=1)


def oof_mcs_survivors(h):
    idx, y, Q = aligned(PROB6, h, "oof")
    wk = idx.get_level_values("week_start")
    L = pd.DataFrame({a: pd.Series(metrics.wis(y, Q[a]), index=wk).groupby(level=0).mean() for a in PROB6})
    surv, _, _ = metrics.model_confidence_set(L.to_numpy(), list(L.columns), alpha=0.10, seed=h)
    return surv or PROB6


def main():
    blk_rows = []
    mcs_rows, ens_rows = [], []
    for h in config.HORIZONS:
        _, oy, oQ = aligned(MLDL4, h, "oof")
        inv = np.array([1.0 / metrics.wis(oy, oQ[a]).mean() for a in MLDL4])
        w_ie = inv / inv.sum()
        _, hy, hQ = aligned(MLDL4, h, "holdout")
        c_ie = wmean_quantiles(w_ie, hQ, MLDL4)
        wis_ie, mae_ie = metrics.wis(hy, c_ie).mean(), np.abs(hy - c_ie[:, 2]).mean()

        surv = oof_mcs_survivors(h)
        _, sy, sQ = aligned(surv, h, "oof")
        k = len(surv)

        def obj(w):
            w = np.clip(w, 0, None)
            w = w / w.sum() if w.sum() > 0 else np.ones(k) / k
            return metrics.wis(sy, wmean_quantiles(w, sQ, surv)).mean()

        res = minimize(obj, np.ones(k) / k, method="SLSQP", bounds=[(0, 1)] * k,
                       constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                       options={"maxiter": 200, "ftol": 1e-9})
        w_st = np.clip(res.x, 0, None)
        w_st = w_st / w_st.sum()
        _, hsy, hsQ = aligned(surv, h, "holdout")
        c_st = wmean_quantiles(w_st, hsQ, surv)
        wis_st, mae_st = metrics.wis(hsy, c_st).mean(), np.abs(hsy - c_st[:, 2]).mean()

        em = pd.read_parquet(WORK / f"arm_ens_mldl_h{h}.parquet")
        em = em[em.split == "holdout"]
        wis_med = metrics.wis(em.y_true.to_numpy(float), em[QL].to_numpy(float)).mean()
        mae_med = np.abs(em.y_true.to_numpy(float) - em.q50.to_numpy(float)).mean()

        ens_rows.append({"horizon": h, "wis_untrained_median": wis_med, "mae_untrained_median": mae_med,
                         "wis_inverse_error": wis_ie, "mae_inverse_error": mae_ie,
                         "wis_stacked": wis_st, "mae_stacked": mae_st,
                         "stack_components": "+".join(surv),
                         "stack_weights": "+".join(f"{a}:{w:.2f}" for a, w in zip(surv, w_st))})

        d = pd.read_parquet(OUT / f"predictions_h{h}.parquet")
        d = d[(d.split == "holdout") & (d.seed.fillna(-1) == -1)]
        L = pd.DataFrame({m: pd.Series(metrics.wis(s.y_true.to_numpy(float), s[QL].to_numpy(float)),
                                       index=s.week_start.to_numpy()).groupby(level=0).mean()
                          for m, s in d.groupby("model")}).dropna()
        mcs, pval, elim = metrics.model_confidence_set(L.to_numpy(), list(L.columns), alpha=0.10, seed=h)
        for m in L.columns:
            mcs_rows.append({"horizon": h, "model": m, "mcs_pvalue": pval[m], "in_mcs_90": m in mcs})

        for block in MCS_BLOCK_SWEEP:
            members, pvalues, _ = metrics.model_confidence_set(L.to_numpy(), list(L.columns),
                                                     alpha=0.10, block=block, seed=h)
            blk_rows.append({"horizon": h, "block": block, "set_size": len(members),
                             "deployed_in_set": config.DEPLOYED_MODEL in members,
                             "members": "+".join(sorted(members))})
        print(f"  h{h:2d}: MCS(90%) = {sorted(mcs)}  | stack over {surv}  "
              f"WIS med {wis_med:.3f} / inv-err {wis_ie:.3f} / stack {wis_st:.3f}", flush=True)

    pd.DataFrame(mcs_rows).to_csv(OUT / "mcs_by_horizon.csv", index=False)
    blocks = pd.DataFrame(blk_rows)
    blocks.to_csv(OUT / "mcs_block_sensitivity.csv", index=False)
    sizes = blocks.groupby("block").set_size.agg(["min", "max", "mean"])
    print(f"\nMCS block sensitivity ({len(MCS_BLOCK_SWEEP)} blocks x 13 horizons):")
    for b, r in sizes.iterrows():
        print(f"    block {int(b):2d}: set size {int(r['min'])} to {int(r['max'])}, mean {r['mean']:.1f}")
    print(f"    {config.DEPLOYED_MODEL} in the 90% set at "
          f"{int(blocks.deployed_in_set.sum())} of {len(blocks)} block-horizon combinations")
    pd.DataFrame(ens_rows).to_csv(OUT / "trained_ensembles_wis.csv", index=False)

    mdf = pd.DataFrame(mcs_rows)
    size = mdf[mdf.in_mcs_90].groupby("horizon").size()
    print(f"\nMCS(90%) size by horizon: {dict(size)}")
    rf_in = mdf[(mdf.model == config.DEPLOYED_MODEL) & (mdf.in_mcs_90)].horizon.tolist()
    print(f"  deployed {config.DEPLOYED_MODEL} in the MCS at horizons: {rf_in}")
    edf = pd.DataFrame(ens_rows)
    print(f"  mean test WIS, untrained median {edf.wis_untrained_median.mean():.3f}, "
          f"inverse-error {edf.wis_inverse_error.mean():.3f}, stacked {edf.wis_stacked.mean():.3f}")
    print("wrote mcs_by_horizon.csv + trained_ensembles_wis.csv")


if __name__ == "__main__":
    main()
