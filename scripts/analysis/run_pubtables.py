import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_THREADING_LAYER", "GNU")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd

from src import config, data, metrics

QCOLS = ["q05", "q25", "q50", "q75", "q95"]


def epiweek_span(df):
    lo = df.sort_values("week_start").iloc[0]
    hi = df.sort_values("week_start").iloc[-1]
    return f"{int(lo.year)}-W{int(lo.week):02d} to {int(hi.year)}-W{int(hi.week):02d}"


def cohort_table():
    p = data.load_panel()
    train = data.temporal_train_mask(p)
    dev, hold = p[train], p[~train]

    thr = metrics.outbreak_threshold(dev[["province", "y"]])
    alert_prev = float((dev["y"] > dev["province"].map(thr)).mean() * 100)

    y = dev["y"].to_numpy(float)
    q25, q50, q75 = np.percentile(y, [25, 50, 75])
    clim = [c for c in ("temp_mean", "total_precip_mm", "rh_mean") if c in dev.columns]
    miss = float(dev[["y"] + clim].isna().mean().mean() * 100)
    from src import features as features
    feature_set = features.build_features(p, horizon=1)
    feature_frame = feature_set.frame.merge(p[["province", "week_start"]].assign(is_training=train.to_numpy()),
                         on=["province", "week_start"], how="left")
    train_frame = feature_frame[feature_frame["is_training"]]
    with_missing = [c for c in feature_set.features if train_frame[c].isna().any()]
    worst = max((train_frame[c].isna().mean() * 100 for c in with_missing), default=0.0)

    DEV = "Analytic sample (training rows, 2016-2023)"
    rows = [
        (DEV, "Provinces", "77"),
        (DEV, "Province-weeks", f"{len(dev):,}"),
        (DEV, "Calendar span", epiweek_span(dev)),
        (DEV, "Weekly dengue cases per province, median (IQR)", f"{q50:.0f} ({q25:.0f} to {q75:.0f})"),
        (DEV, "Weekly dengue cases per province, range", f"{int(y.min())} to {int(y.max())}"),
        (DEV, "Weekly dengue cases per province, mean", f"{y.mean():.1f}"),
        (DEV, "Province-weeks with zero cases", f"{(y == 0).mean() * 100:.1f}%"),
        (DEV, "Missing source values (cases, temperature, humidity, rainfall)", f"{miss:.1f}%"),
        (DEV, "Predictors with structural missingness (lag warm-up; week 53 with no prior-year match)",
         f"{len(with_missing)} of {len(feature_set.features)}, up to {worst:.1f}%; median-imputed from training "
         f"rows, with missingness indicators on the deep lags"),
        ("Test set (size and span only)", "Test rows",
         f"{len(hold):,} province-weeks ({epiweek_span(hold)})"),
    ]
    out = pd.DataFrame(rows, columns=["section", "characteristic", "value"])
    out.to_csv("models/table1_cohort.csv", index=False)
    print(f"  wrote models/table1_cohort.csv  ({len(out)} rows; training={len(dev):,}, test={len(hold):,}, "
          f"alert_prev={alert_prev:.1f}%, zero={100*(y==0).mean():.1f}%, miss={miss:.1f}%)")
    return out


HEADLINE_MODELS = [
    ("random_forest", "Random forest (deployed)"),
    ("ens_all", "6-model combined forecast"),
    ("nb_glm", "NB-GLM"),
    ("seasonal_median", "Seasonal median"),
    ("random_walk", "Random walk"),
    ("seasonal_naive", "Seasonal naive (reference)"),
]


def load_test_wis_by_target_week(model):
    frames = []
    for h in range(1, 14):
        d = pd.read_parquet(config.predictions_path(h))
        d = d[d["split"] == "holdout"]
        if "scope" in d:
            d = d[d["scope"] == "all_province"]
        if "seed" in d:
            d = d[d["seed"].fillna(-1) == -1]
        d = d[d["model"] == model].dropna(subset=["y_pred"])
        w = metrics.wis(d["y_true"].to_numpy(), d[QCOLS].to_numpy())
        frames.append(pd.DataFrame({"target_week": d["week_start"].to_numpy(), "wis": w}))
    return pd.concat(frames, ignore_index=True)


def block_bootstrap_ci(by_target_week, n_boot=2000, block=10, seed=0):
    rng = np.random.RandomState(seed)
    groups = {t: g["wis"].to_numpy() for t, g in by_target_week.groupby("target_week")}
    origins = sorted(groups)
    T = len(origins)
    n_blocks = int(np.ceil(T / block))
    boots = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.randint(0, T - block + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:T]
        vals = np.concatenate([groups[origins[i]] for i in idx])
        boots[b] = vals.mean()
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def headline_table():
    lb = pd.read_csv("models/phase3_leaderboard.csv").set_index("model")
    ref_wis = float(lb.loc["seasonal_naive", "WIS"])
    rows = []
    for key, label in HEADLINE_MODELS:
        r = lb.loc[key]
        by_week = load_test_wis_by_target_week(key)
        point = float(by_week["wis"].mean())
        assert abs(point - float(r["WIS"])) < 1e-3, f"{key}: recomputed WIS {point} != stored score {r['WIS']}"
        lo, hi = block_bootstrap_ci(by_week)
        rows.append({
            "model_key": key, "model": label,
            "wis": float(r["WIS"]), "wis_lo": lo, "wis_hi": hi,
            "rel_wis": float(r["WIS"]) / ref_wis,
            "mae": float(r["MAE"]),
            "cov50": float(r["cov50"]), "cov90": float(r["cov90"]),
            "alert_sens": float(r["outbreak_sens"]), "alert_spec": float(r["outbreak_spec"]),
            "alert_prec": float(r["outbreak_prec"]),
            "lead_wk": float(r["outbreak_lead_wk"]),
        })
        print(f"  {label:28s} WIS {point:6.2f} [{lo:5.2f}, {hi:5.2f}]  relWIS {rows[-1]['rel_wis']:.2f}  "
              f"cov90 {r['cov90']:.2f}  alert sens {r['outbreak_sens']:.2f}")
    out = pd.DataFrame(rows)
    out.to_csv("models/table3_headline.csv", index=False)
    print(f"  wrote models/table3_headline.csv  ({len(out)} rows)")
    return out


def alert_precision_provinces():
    panel = data.load_panel()
    dev = panel[data.temporal_train_mask(panel).to_numpy()]
    thr = metrics.outbreak_threshold(dev[["province", "y"]])
    rows = []
    for key in sorted(pd.read_csv("models/phase3_leaderboard.csv")["model"]):
        n, alerts = [], 0
        for h in config.HORIZONS:
            d = pd.read_parquet(config.MODELS_DIR / f"predictions_h{h}.parquet")
            d = d[(d.split == "holdout") & (d.model == key) & (d.seed == -1)]
            if not len(d):
                continue
            om = metrics.outbreak_metrics(d, thr)
            n.append(int(om.precision.notna().sum()))
            t = d.province.map(thr)
            alerts += int((d.y_pred > t).sum())
        if not n:
            continue
        rows.append({"model": key, "n_prov_min": min(n), "n_prov_max": max(n),
                     "n_provinces": 77, "alerts_issued": alerts})
    out = pd.DataFrame(rows)
    out.to_csv("models/alert_precision_provinces.csv", index=False)
    print(f"  wrote models/alert_precision_provinces.csv  ({len(out)} models)")
    return out


def main():
    print("[1/3] Table S2, study data (training statistics; test size and span only) ...")
    cohort_table()
    print("[2/3] Table 1, test performance (WIS with block-bootstrap confidence interval) ...")
    headline_table()
    print("[3/3] Alert-precision denominators (how many provinces each model's precision averages over) ...")
    alert_precision_provinces()
    print("Done. Three artifacts written to models/.")


if __name__ == "__main__":
    main()
