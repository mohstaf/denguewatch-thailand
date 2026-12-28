import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import numpy as np
import pandas as pd
from src import config, metrics

QCOLS = ["q05", "q25", "q50", "q75", "q95"]


def weekly_loss(df, loss):
    d = df.dropna(subset=["y_pred"]).copy()
    if loss == "wis":
        d["loss"] = metrics.wis(d.y_true.to_numpy(float), d[QCOLS].to_numpy(float))
    else:
        d["loss"] = (d.y_true - d.y_pred).abs()
    return d.groupby("week_start")["loss"].mean()


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    adj = np.empty(n); run = 1.0
    for i in range(n - 1, -1, -1):
        run = min(run, p[o[i]] * n / (i + 1))
        adj[o[i]] = run
    return adj


def main():
    dm_model = config.DEPLOYED_MODEL
    rows = []

    for h in config.HORIZONS:
        pp_fp = config.MODELS_DIR / f"scope_perprov_h{h}.parquet"
        if not pp_fp.exists():
            continue
        per = pd.read_parquet(pp_fp)
        per = per[per.split == "holdout"] if "split" in per else per

        ap_fp = config.MODELS_DIR / f"scope_allprov_h{h}.parquet"
        if ap_fp.exists():
            allp = pd.read_parquet(ap_fp)
            allp = allp[allp.split == "holdout"] if "split" in allp else allp
            src = "matched refit"
        else:
            fr = config.MODELS_DIR / f"predictions_h{h}.parquet"
            if not fr.exists():
                continue
            allp = metrics.select_rows(pd.read_parquet(fr), split="holdout",
                                   scope="all_province", model=dm_model)
            src = "model comparison"
        if not len(allp) or not len(per):
            continue

        for loss in ("wis", "abs"):
            la, lb = weekly_loss(allp, loss), weekly_loss(per, loss)
            stat, p = metrics.diebold_mariano(la, lb, horizon=h)
            common = la.index.intersection(lb.index)
            rows.append({"horizon": h, "loss": loss, "dm_stat": float(stat), "p_raw": float(p),
                         "mean_loss_all": float(la.loc[common].mean()),
                         "mean_loss_per": float(lb.loc[common].mean()),
                         "n_weeks": int(len(common)), "source": src})
        print(f"  h{h}: DM done ({src})", flush=True)

    df = pd.DataFrame(rows)
    for loss in df.loss.unique():
        m = df.loss == loss
        df.loc[m, "p_adj"] = bh(df.loc[m, "p_raw"].to_numpy())
    df["allprov_sig_better"] = (df.dm_stat < 0) & (df.p_adj < 0.05)
    df = df[["horizon", "loss", "dm_stat", "p_raw", "p_adj", "mean_loss_all", "mean_loss_per",
             "n_weeks", "allprov_sig_better", "source"]]
    df.to_csv(config.MODELS_DIR / "scope_dm_by_horizon.csv", index=False)

    print("\nDiebold-Mariano: all-province vs per-province (a negative statistic favours all-province)")
    print(df.to_string(index=False))
    for loss in df.loss.unique():
        s = df[df.loss == loss]
        print(f"\n{loss.upper()}: all-province significantly better at "
              f"{int(s.allprov_sig_better.sum())}/{len(s)} horizons (BH-adjusted, alpha=0.05)")
    prim = df[(df.horizon == 1)]
    if len(prim):
        print("\nPRIMARY (h=1, matched refits):")
        for _, r in prim.iterrows():
            print(f"  {r.loss.upper():4s} all={r.mean_loss_all:.3f} per={r.mean_loss_per:.3f}  "
                  f"DM={r.dm_stat:+.3f}  p_raw={r.p_raw:.2e}  p_adj={r.p_adj:.2e}  "
                  f"{'significant' if r.allprov_sig_better else 'not significant'}")


if __name__ == "__main__":
    main()
