import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import numpy as np
import pandas as pd
from src import config, metrics, data
from scripts.figures import figures, style

QCOLS = ["q05", "q25", "q50", "q75", "q95"]


def rf_holdout(h):
    df = pd.read_parquet(config.MODELS_DIR / f"predictions_h{h}.parquet")
    df = df[(df.model == config.DEPLOYED_MODEL) & (df.split == "holdout") & (df.seed == -1)]
    return df.reset_index(drop=True)


def outbreak_thresholds():
    panel = data.load_panel()
    train = panel[data.temporal_train_mask(panel)]
    return metrics.outbreak_threshold(train[["province", "y"]])


def labelled(h, thr):
    d = rf_holdout(h).copy()
    d["thr"] = d["province"].map(thr)
    d["label"] = (d["y_true"] > d["thr"]).astype(int)
    return d


def figure5():
    d1 = rf_holdout(1)
    Q1 = d1[QCOLS].to_numpy(float)
    pit_h1 = metrics.pit_values(d1["y_true"].to_numpy(float), Q1)

    cov = {}
    for h in (1, 4, 13):
        d = rf_holdout(h)
        qc = metrics.quantile_coverage(d["y_true"].to_numpy(float), d[QCOLS].to_numpy(float))
        cov[h] = np.array([r["empirical"] for r in qc["per_level"]])

    width = np.array([float((rf_holdout(h)["q95"] - rf_holdout(h)["q05"]).mean())
                      for h in config.HORIZONS])

    fig = figures.fig05_calibration(pit_h1, cov, width)
    style.save(fig, "f05_calibration")
    print("  wrote figures/main/pdf,png/f05_calibration")
    print(f"  PIT n={pit_h1.size}; coverage h1={np.round(cov[1],3).tolist()} "
          f"h4={np.round(cov[4],3).tolist()} h13={np.round(cov[13],3).tolist()}")
    print(f"  90% width h1..h13 = {np.round(width,1).tolist()}")


def figure9():
    from sklearn.metrics import (roc_auc_score, average_precision_score,
                                 roc_curve, precision_recall_curve)
    thr = outbreak_thresholds()

    h_all = list(config.HORIZONS)
    auroc, auprc = [], []
    for h in h_all:
        d = labelled(h, thr)
        auroc.append(float(roc_auc_score(d["label"], d["y_pred"])))
        auprc.append(float(average_precision_score(d["label"], d["y_pred"])))
    disc = {"h": h_all, "auroc": np.array(auroc), "auprc": np.array(auprc)}

    roc, pr = {}, {}
    for h in (1, 4, 13):
        d = labelled(h, thr)
        fpr, tpr, _ = roc_curve(d["label"], d["y_pred"])
        prec, rec, _ = precision_recall_curve(d["label"], d["y_pred"])
        roc[h] = (fpr, tpr)
        pr[h] = (rec, prec)
    base_rate = float(labelled(1, thr)["label"].mean())

    d1 = labelled(1, thr)
    obs = d1["label"].to_numpy().astype(bool)
    alert = (d1["y_pred"] > d1["thr"]).to_numpy()
    cm = np.zeros((2, 2))
    for oi, ob in enumerate((False, True)):
        sel = obs == ob
        n = int(sel.sum())
        cm[oi, 0] = float(np.sum(~alert & sel) / n)
        cm[oi, 1] = float(np.sum(alert & sel) / n)

    fig = figures.fig09_outbreak_discrimination(disc, roc, pr, cm, base_rate)
    style.save(fig, "f09_outbreak_discrimination")
    print("  wrote figures/main/pdf,png/f09_outbreak_discrimination")
    print(f"  base rate (test) = {base_rate:.3f}")
    print(f"  AUROC h1/4/13 = {auroc[0]:.3f}/{auroc[3]:.3f}/{auroc[12]:.3f}; "
          f"AUPRC = {auprc[0]:.3f}/{auprc[3]:.3f}/{auprc[12]:.3f}")
    print(f"  h1 confusion (row-norm): Below[{cm[0,0]:.2f},{cm[0,1]:.2f}] "
          f"Above[{cm[1,0]:.2f},{cm[1,1]:.2f}]: sens {cm[1,1]:.2f}, spec {cm[0,0]:.2f}")


def warning_attainment(h, thr):
    d = labelled(h, thr)
    leads = []
    for _, g in d.groupby("province"):
        g = g.sort_values("week_start")
        obs = g["label"].to_numpy().astype(bool)
        alert = (g["y_pred"].to_numpy() > g["thr"].to_numpy())
        n = len(obs)
        onsets = np.where(obs & ~np.r_[False, obs[:-1]])[0]
        for o in onsets:
            lead = -1
            j = 0
            while o + j < n and obs[o + j] and j <= h:
                if alert[o + j]:
                    lead = h - j
                    break
                j += 1
            leads.append(lead)
    leads = np.array(leads)
    k = np.arange(0, h + 1)
    S = np.array([float(np.mean(leads >= kk)) for kk in k])
    return k, S, int(leads.size), int((leads < 0).sum())


def tercile_rates(thr, terc):
    d = labelled(1, thr).copy()
    d["terc"] = d["province"].map(terc)
    obs = (d["y_true"] > d["thr"]).to_numpy()
    alert = (d["y_pred"] > d["thr"]).to_numpy()
    sens, spec = [], []
    for t in ("low", "medium", "high"):
        m = (d["terc"] == t).to_numpy()
        o, al = obs[m], alert[m]
        tp = int(np.sum(al & o)); fn = int(np.sum(~al & o))
        tn = int(np.sum(~al & ~o)); fp = int(np.sum(al & ~o))
        sens.append(tp / (tp + fn) if (tp + fn) else np.nan)
        spec.append(tn / (tn + fp) if (tn + fp) else np.nan)
    return {"sens": sens, "spec": spec}


def figure10():
    thr = outbreak_thresholds()
    panel = data.load_panel()
    terc = data.incidence_tercile(data.province_meta(panel[data.temporal_train_mask(panel)]))

    d1 = labelled(1, thr)
    def count_onsets(g):
        obs = g.sort_values("week_start")["label"].to_numpy().astype(bool)
        return int(np.sum(obs & ~np.r_[False, obs[:-1]]))
    prov_stats = (d1.groupby("province")[["week_start", "label", "y_true"]]
                  .apply(lambda g: pd.Series({"onsets": count_onsets(g), "total": g["y_true"].sum()}))
                  .sort_values(["onsets", "total"], ascending=False))
    province = prov_stats.index[0]
    a = d1[d1.province == province].sort_values("week_start").reset_index(drop=True)
    thr_p = float(a["thr"].iloc[0])

    warn = {}
    for h in (1, 4, 13):
        k, S, n, miss = warning_attainment(h, thr)
        warn[h] = (k, S)
        print(f"  warn h{h}: {n} onsets, {miss} never warned; S(0)={S[0]:.2f} S({h})={S[-1]:.2f}")

    rates = tercile_rates(thr, terc)

    fig = figures.fig10_operational(a, thr_p, warn, rates)
    style.save(fig, "f10_operational")
    print("  wrote figures/main/pdf,png/f10_operational")
    print(f"  panel A province = {province} (onsets={int(prov_stats.iloc[0]['onsets'])}, thr={thr_p:.0f})")
    print(f"  tercile sens = {np.round(rates['sens'],2).tolist()}; spec = {np.round(rates['spec'],2).tolist()}")


def figure3():
    depth = pd.read_csv(config.MODELS_DIR / "phase6_depth_mae.csv")
    fig = figures.fig03_validation_depth(data.load_panel(), depth)
    style.save(fig, "f03_validation_depth")
    rec = int(depth.loc[depth.recommended, "depth_years"].iloc[0])
    print("  wrote figures/main/pdf,png/f03_validation_depth")
    print(f"  depth curve {depth.mae.iloc[0]:.2f} to {depth.mae.iloc[-1]:.2f} cases/week; recommended {rec} yr")


def main():
    print(f"deployed model = {config.DEPLOYED_MODEL}; test result figures")
    print("[0/4] Figure 3 (validation design + depth) ...")
    figure3()
    print("[1/4] Figure 5 (calibration) ...")
    figure5()
    print("[2/4] Figure 9 (weeks above threshold) ...")
    figure9()
    print("[3/4] Figure 10 (operational) ...")
    figure10()


if __name__ == "__main__":
    main()
