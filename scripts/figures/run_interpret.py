import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import argparse
import json
import time
import numpy as np
import pandas as pd
import shap
from src import models, config, run_phase3

WORK = config.MODELS_DIR / "phase3_work"
CKPT = config.MODELS_DIR / "phase3_work" / "shap_ckpt"
OUT = config.MODELS_DIR
PROD_PER_PROV = 13
HZ = list(config.HORIZONS)
CONVERGE_HZ = [1, 7, 13]
CONVERGE_PER_PROV = [1, 2, 4, 7, 13]


def feature_family(f):
    if f.startswith("y_lag") or f == "y_prioryear":
        return "Autoregressive"
    if f.startswith(("temp_mean", "rh_mean", "total_precip")):
        return "Climate"
    if f.startswith(("sin", "cos")):
        return "Seasonal"
    return "Context"


def fit_forest(h):
    train, _, feats = run_phase3.prepare(h)
    params = dict(json.loads((WORK / f"tune_random_forest_h{h}.json").read_text())["params"])
    params["n_jobs"] = 1
    rf = models.RandomForestModel(h, "log1p", params).fit(train, feats)
    rf.model.n_jobs = 1
    return train, feats, rf


def sample_rows(train, n=None, per_prov=None):
    if per_prov is None:
        per_prov = max(3, -(-n // train["province"].nunique()))
    return (train.groupby("province", group_keys=False)
            .apply(lambda g: g.sample(min(len(g), per_prov), random_state=config.SEED),
                   include_groups=True)
            .reset_index(drop=True))


def shap_cols(rf, samp, feats):
    X = models.finite_prep_apply(models.Xof(samp, feats), rf.prep_state)
    sv = shap.TreeExplainer(rf.model).shap_values(X, check_additivity=False)
    return sv, list(X.columns)


def fold_features(col_ms, cols, feats):
    return {f: float(sum(col_ms[j] for j, c in enumerate(cols) if c == f or c == f + "__isna"))
            for f in feats}


def fold_se(sv, cols, feats, provinces):
    a = np.abs(sv)
    out = {}
    for f in feats:
        j = [k for k, c in enumerate(cols) if c == f or c == f + "__isna"]
        per_row = a[:, j].sum(1)
        pm = pd.Series(per_row).groupby(pd.Series(provinces).values).mean()
        out[f] = float(pm.std(ddof=1) / np.sqrt(len(pm))) if len(pm) > 1 else float("nan")
    return out


def converge():
    rows = []
    for h in CONVERGE_HZ:
        t0 = time.time()
        train, feats, rf = fit_forest(h)
        per_n, nrows = {}, {}
        for pp in CONVERGE_PER_PROV:
            samp = sample_rows(train, per_prov=pp)
            sv, cols = shap_cols(rf, samp, feats)
            per_n[pp] = pd.Series(fold_features(np.abs(sv).mean(0), cols, feats))
            nrows[pp] = len(samp)
            print(f"  h{h} {pp}/province: {len(samp)} rows "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
        assert len(set(nrows.values())) == len(CONVERGE_PER_PROV), \
            f"grid collapsed to duplicate draws: {nrows}"
        ref = per_n[max(CONVERGE_PER_PROV)]
        for pp, v in per_n.items():
            rel = ((v - ref).abs() / ref.replace(0, np.nan)).max()
            rows.append({"horizon": h, "rows_per_province": pp, "n_rows": nrows[pp],
                         "is_four_per_province": pp == 4,
                         "used_rows_per_province": PROD_PER_PROV,
                         "spearman_vs_largest": float(v.corr(ref, method="spearman")),
                         "max_rel_err_vs_largest": float(rel),
                         "top_feature_matches": bool(v.idxmax() == ref.idxmax())})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "shap_sample_convergence.csv", index=False)
    print("\nSHAP attribution by sample size, each draw against the largest at the same horizon")
    print(d.to_string(index=False))
    at = d[d.is_four_per_province]
    print(f"\nat 4 rows per province: min Spearman {at.spearman_vs_largest.min():.4f}, "
          f"max relative error {at.max_rel_err_vs_largest.max():.3f}, "
          f"top feature matches at {int(at.top_feature_matches.sum())}/{len(at)} horizons")


MAP_HORIZON = 7


def shares():
    t0 = time.time()
    train, feats, rf = fit_forest(MAP_HORIZON)
    samp = sample_rows(train, per_prov=PROD_PER_PROV)
    sv, cols = shap_cols(rf, samp, feats)
    rain = [c for c in feats if c.startswith("total_precip_mm_lag")]
    ridx = {c: cols.index(c) for c in rain}
    asv = np.abs(sv)
    rows = []
    for prov, g in samp.groupby("province"):
        gi = g.index.to_numpy()
        m = {c: float(asv[gi, ridx[c]].mean()) for c in rain}
        tot = sum(m.values())
        for c, v in m.items():
            rows.append({"horizon": MAP_HORIZON, "province": prov,
                         "lag": int(c.split("_lag_")[1]),
                         "mean_abs_shap": v,
                         "share": (v / tot) if tot > 0 else np.nan})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "shap_rainfall_shares.csv", index=False)
    top = d[d.lag == 12]
    print(f"\nrainfall attribution share, h={MAP_HORIZON}, {len(samp)} rows "
          f"({(time.time() - t0) / 60:.1f} min)")
    print(f"  12-week lag share across the 77 provinces: "
          f"min {top.share.min():.3f}, median {top.share.median():.3f}, max {top.share.max():.3f}")
    print(f"  provinces where the 12-week lag holds >50% of rainfall attribution: "
          f"{int((top.share > 0.5).sum())}/{len(top)}")
    print(f"  mean share by lag:\n{d.groupby('lag').share.mean().to_string()}")


def main():
    assert config.DEPLOYED_MODEL == "random_forest", f"this runner is for the random forest; deployed={config.DEPLOYED_MODEL}"
    imp_rows, rain_rows = [], []
    t0 = time.time()
    CKPT.mkdir(parents=True, exist_ok=True)
    done = []
    for h in HZ:
        ci, cr = CKPT / f"imp_h{h}.csv", CKPT / f"rain_h{h}.csv"
        if ci.exists() and cr.exists():
            imp_rows.extend(pd.read_csv(ci).to_dict("records"))
            rain_rows.extend(pd.read_csv(cr).to_dict("records"))
            done.append(h)
            print(f"  h{h}: loaded from checkpoint", flush=True)
            continue
        h_imp, h_rain = [], []
        train, feats, rf = fit_forest(h)
        samp = sample_rows(train, per_prov=PROD_PER_PROV)
        sv, cols = shap_cols(rf, samp, feats)
        se = fold_se(sv, cols, feats, samp["province"])
        for f, v in fold_features(np.abs(sv).mean(0), cols, feats).items():
            h_imp.append({"horizon": h, "feature": f, "family": feature_family(f),
                          "mean_abs_shap": v, "se_clustered": se[f], "n_rows": len(samp)})
        rain = [c for c in feats if c.startswith("total_precip_mm_lag")]
        ridx = {c: cols.index(c) for c in rain}
        asv = np.abs(sv)
        for prov, g in samp.groupby("province"):
            gi = g.index.to_numpy()
            means = {c: asv[gi, ridx[c]].mean() for c in rain}
            dom = max(means, key=means.get)
            h_rain.append({"horizon": h, "province": prov,
                           "dominant_rain_lag": int(dom.split("_lag_")[1])})
        pd.DataFrame(h_imp).to_csv(ci, index=False)
        pd.DataFrame(h_rain).to_csv(cr, index=False)
        imp_rows.extend(h_imp); rain_rows.extend(h_rain)
        print(f"  h{h}: SHAP on {len(samp)} rows, {len(feats)} features "
              f"({(time.time() - t0) / 60:.1f} min), saved", flush=True)
    if done:
        print(f"  resumed: {len(done)}/{len(HZ)} horizons loaded from checkpoint {done}", flush=True)

    imp = pd.DataFrame(imp_rows)
    imp.to_csv(OUT / "shap_feature_importance.csv", index=False)

    from scripts.figures.figures import f7_label
    h1 = imp[imp.horizon == 1]
    rows = []
    for r in h1.itertuples():
        lab, fam = f7_label(r.feature)
        rows.append({"label": lab, "family": fam, "mean_abs_shap": r.mean_abs_shap})
    (pd.DataFrame(rows).groupby(["label", "family"], as_index=False).mean_abs_shap.sum()
       .sort_values("mean_abs_shap", ascending=False)
       .to_csv(OUT / "shap_mean_abs_h1.csv", index=False))
    print(f"  wrote shap_mean_abs_h1.csv ({len(rows)} features at h=1)", flush=True)
    pd.DataFrame(rain_rows).to_csv(OUT / "shap_rainfall_dominance.csv", index=False)

    nat = (imp.groupby(["family", "feature"])["mean_abs_shap"].mean()
           .sort_values(ascending=False).reset_index())
    print(f"\nNational mean|SHAP| per feature (deployed random forest, averaged over horizons {HZ})")
    for _, r in nat.iterrows():
        print(f"  {r['feature']:22} {r['family']:14} {r['mean_abs_shap']:.4f}")
    print("\nmean|SHAP| by family")
    print(imp.groupby("family")["mean_abs_shap"].sum().div(len(HZ)).sort_values(ascending=False).to_string())
    rd = pd.DataFrame(rain_rows)
    print("\ndominant rainfall lag, province-count (pooled over horizons)")
    print(rd.dominant_rain_lag.value_counts().sort_index().to_string())

    from scripts.figures import figures, style
    sf = OUT / "shap_rainfall_shares.csv"
    if sf.exists():
        style.save(figures.fig07_feature_attribution(imp, pd.read_csv(sf)), "f07_feature_attribution")
        print("\nrendered figures/main/pdf,png/f07_feature_attribution", flush=True)
    else:
        print(f"\nFigure 7 needs {sf.name}; run: python -m scripts.figures.run_interpret --shares", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--converge", action="store_true",
                    help="measure whether the SHAP sample size changes the attribution")
    ap.add_argument("--shares", action="store_true",
                    help="per-province rainfall-lag attribution shares at the mapped horizon")
    a = ap.parse_args()
    converge() if a.converge else (shares() if a.shares else main())
