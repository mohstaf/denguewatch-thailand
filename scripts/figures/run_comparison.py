import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import numpy as np
import pandas as pd
from src import config, metrics
from scripts.figures import figures, style

QCOLS = ["q05", "q25", "q50", "q75", "q95"]
WIS_MODELS = ["seasonal_median", "random_walk", "seasonal_naive", "nb_glm", "bayes", "random_forest",
              "lightgbm", "xgboost", "quantile_lgbm", "lstm", "ann", "ens_mldl", "ens_all"]
DM_MODELS = ["ens_mldl", "random_forest", "quantile_lgbm", "lightgbm", "xgboost", "lstm", "nb_glm"]
DM_EXTRA = ["ann", "bayes", "seasonal_median", "seasonal_naive", "random_walk", "ens_all"]
DM_H = 4


def holdout(h):
    d = pd.read_parquet(config.MODELS_DIR / f"predictions_h{h}.parquet")
    return d[(d.split == "holdout") & (d.seed == -1)]


def wis_week(d, m):
    s = d[d.model == m].copy()
    s["wl"] = metrics.wis(s["y_true"].to_numpy(float), s[QCOLS].to_numpy(float))
    return s.groupby("week_start")["wl"].mean()


def dm_lrv(d, h, lag, kernel):
    from scipy import stats
    T = len(d)
    if T < 8 or np.allclose(d, 0):
        return np.nan, np.nan
    dbar = d.mean()
    var = np.mean((d - dbar) ** 2)
    for k in range(1, lag + 1):
        cov = np.mean((d[k:] - dbar) * (d[:-k] - dbar))
        var += 2.0 * (1.0 if kernel == "rectangular" else 1.0 - k / (lag + 1)) * cov
    var = var / T
    if var <= 0:
        return np.nan, np.nan
    stat = dbar / np.sqrt(var) * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return float(stat), float(2.0 * (1.0 - stats.t.cdf(abs(stat), df=T - 1)))


def dm_padj(d, models):
    wl = {m: wis_week(d, m) for m in models}
    n = len(models)
    P = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if i != j:
                P[i, j] = metrics.diebold_mariano(wl[models[i]], wl[models[j]], horizon=DM_H)[1]
    iu, ju = np.triu_indices(n, k=1)
    padj = metrics.benjamini_hochberg(P[iu, ju])
    return {tuple(sorted((models[i], models[j]))): float(padj[k])
            for k, (i, j) in enumerate(zip(iu, ju))}


def verify_dm_family(d):
    base, wide = dm_padj(d, DM_MODELS), dm_padj(d, DM_MODELS + DM_EXTRA)
    flips = [(k, base[k], wide[k]) for k in base if (base[k] < 0.05) != (wide[k] < 0.05)]
    assert not flips, ("adding " + ",".join(DM_EXTRA) + " to the DM family changes published "
                       "results: " + "; ".join(f"{a}/{b} q {p:.4g} to {q:.4g}" for (a, b), p, q in flips))
    extra = {k: v for k, v in wide.items() if set(k) & set(DM_EXTRA)}
    print(f"DM family check: +{','.join(DM_EXTRA)}: {len(wide)} pairs, 0 of {len(base)} "
          f"published results change (max |dq| {max(abs(wide[k]-base[k]) for k in base):.3g}); "
          f"{sum(v < 0.05 for v in extra.values())}/{len(extra)} of the added pairs significant")


def main():
    wis = pd.DataFrame(index=WIS_MODELS, columns=list(config.HORIZONS), dtype=float)
    for h in config.HORIZONS:
        d = holdout(h)
        for m in WIS_MODELS:
            s = d[d.model == m]
            wis.loc[m, h] = float(metrics.wis(s["y_true"].to_numpy(float), s[QCOLS].to_numpy(float)).mean())
    wis.to_csv(config.MODELS_DIR / "phase4_wis_matrix.csv")

    d4 = holdout(DM_H)
    wl = {m: wis_week(d4, m) for m in DM_MODELS}
    n = len(DM_MODELS)
    D = np.full((n, n), np.nan); P = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            stat, p = metrics.diebold_mariano(wl[DM_MODELS[i]], wl[DM_MODELS[j]], horizon=DM_H)
            D[i, j], P[i, j] = stat, p
    iu, ju = np.triu_indices(n, k=1)
    padj_u = metrics.benjamini_hochberg(P[iu, ju])
    Padj = np.full((n, n), np.nan)
    Padj[iu, ju] = padj_u; Padj[ju, iu] = padj_u
    dm = pd.DataFrame(D, index=DM_MODELS, columns=DM_MODELS)
    padj = pd.DataFrame(Padj, index=DM_MODELS, columns=DM_MODELS)
    dm.to_csv(config.MODELS_DIR / "phase4_dm_matrix_h4.csv")
    padj.to_csv(config.MODELS_DIR / "phase4_dm_padj_h4.csv")

    verify_dm_family(d4)

    dep, rival = config.DEPLOYED_MODEL, "quantile_lgbm"
    hrows = []
    for h in config.HORIZONS:
        dh = holdout(h)
        a, b = wis_week(dh, dep), wis_week(dh, rival)
        idx = a.index.intersection(b.index)
        st, pr = metrics.diebold_mariano(a.loc[idx].to_numpy(float), b.loc[idx].to_numpy(float), horizon=h)
        hrows.append({"horizon": h, "dm_stat": st, "p_raw": pr,
                      "wis_deployed": float(a.loc[idx].mean()), "wis_rival": float(b.loc[idx].mean())})
    hdf = pd.DataFrame(hrows)
    hdf["p_adj"] = metrics.benjamini_hochberg(hdf["p_raw"].to_numpy())
    hdf["deployed_sig_better"] = (hdf["dm_stat"] < 0) & (hdf["p_adj"] < 0.05)
    hdf.to_csv(config.MODELS_DIR / "phase4_dm_by_horizon.csv", index=False)
    n_sig_h = int(hdf["deployed_sig_better"].sum())
    lrv_rows = []
    for h in config.HORIZONS:
        dh = holdout(h)
        a, b = wis_week(dh, dep), wis_week(dh, rival)
        idx = a.index.intersection(b.index)
        dd = (a.loc[idx] - b.loc[idx]).to_numpy(float)
        dd = dd[np.isfinite(dd)]
        nw_lag = int(np.floor(4 * (len(dd) / 100) ** (2 / 9)))
        for est, lag, kernel in [("Bartlett, lag h-1", h - 1, "bartlett"),
                                 ("Rectangular, lag h-1", h - 1, "rectangular"),
                                 ("Bartlett, Newey-West bandwidth", nw_lag, "bartlett"),
                                 ("Bartlett, lag 10", 10, "bartlett")]:
            st, pr = dm_lrv(dd, h, lag, kernel)
            lrv_rows.append({"estimator": est, "horizon": h, "lag": lag, "dm_stat": st, "p_raw": pr})
    lrv = pd.DataFrame(lrv_rows)
    lrv["p_adj"] = np.nan
    for est in lrv["estimator"].unique():
        sel = lrv["estimator"] == est
        lrv.loc[sel, "p_adj"] = metrics.benjamini_hochberg(lrv.loc[sel, "p_raw"].to_numpy())
    lrv["deployed_sig_better"] = (lrv["dm_stat"] < 0) & (lrv["p_adj"] < 0.05)
    lrv.to_csv(config.MODELS_DIR / "phase4_dm_lrv_sensitivity.csv", index=False)
    print("significant horizons against " + rival + " by long-run variance estimator: "
          + ", ".join(f"{k} {int(v)}" for k, v in lrv.groupby("estimator", sort=False)["deployed_sig_better"].sum().items()))

    fig = figures.fig04_model_comparison(wis, dm, padj, deployed=config.DEPLOYED_MODEL)
    style.save(fig, "f04_model_comparison")

    f13 = figures.fig13_horizon_by_model(wis)
    style.save(f13, "f13_horizon_by_model")
    crossings = getattr(f13, "crossings", {})
    wis_values, reference = wis.to_numpy(float), wis.loc["seasonal_median"].to_numpy(float)
    never = [m for i, m in enumerate(wis.index) if m != "seasonal_median" and (wis_values[i] >= reference).all()]
    always = [m for i, m in enumerate(wis.index)
               if m != "seasonal_median" and m not in crossings and m not in never]
    print("Figure 13: crosses the seasonal reference at "
          + ", ".join(f"{m} {w:.1f} wk" for m, w in sorted(crossings.items(), key=lambda kv: kv[1]))
          + f"; beats it at all 13 horizons: {len(always)} arms ({', '.join(always)})"
          + f"; never beats it: {', '.join(never) or 'none'}")
    doubling = getattr(f13, "doubling", {})
    print("Figure 13: score doubles at "
          + ", ".join(f"{m} {x:.1f} wk" for m, x in sorted(doubling.items(), key=lambda kv: kv[1]))
          + f"; band {min(doubling.values()):.1f} to {max(doubling.values()):.1f} wk over {len(doubling)} arms; "
          + f"{', '.join(m for m in f13.models_drawn if m not in doubling) or 'none'} never doubles (flat in horizon)")

    print(f"WIS matrix {wis.shape}; DM+BH over {n} models at h={DM_H}")
    print(f"  best WIS at h=1: {wis[1].idxmin()} ({wis[1].min():.2f}); at h=13: {wis[13].idxmin()} ({wis[13].min():.2f})")
    dep = config.DEPLOYED_MODEL
    for other in [m for m in DM_MODELS if m != dep]:
        print(f"  {dep} vs {other:14s}: DM {dm.loc[dep,other]:+.2f}  raw p {P[DM_MODELS.index(dep), DM_MODELS.index(other)]:.3f}"
              f"  BH q {padj.loc[dep,other]:.3f}  {'significant' if padj.loc[dep,other] < 0.05 else 'not significant'}")
    nsig = int((padj.to_numpy() < 0.05).sum() // 2)
    print(f"  pairs significant after BH (q<0.05): {nsig} of {n*(n-1)//2}")
    print(f"  {dep} DM+BH-significant over {rival} at {n_sig_h}/{len(config.HORIZONS)} horizons "
          f"(models/phase4_dm_by_horizon.csv)")
    print("wrote phase4_wis_matrix / phase4_dm_matrix_h4 / phase4_dm_padj_h4 / phase4_dm_by_horizon + Figure 4")


if __name__ == "__main__":
    main()
