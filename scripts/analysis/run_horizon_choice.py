import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import numpy as np
import pandas as pd
from src import data, config, metrics

DM = config.DEPLOYED_MODEL
QCOLS = ["q05", "q25", "q50", "q75", "q95"]
BASELINES = ["random_walk", "seasonal_naive", "seasonal_median"]
PRECISION_FLOOR = 0.50


def holdout(h):
    fp = config.MODELS_DIR / f"predictions_h{h}.parquet"
    if not fp.exists():
        return None
    d = pd.read_parquet(fp)
    return d[(d.model == DM) & (d.split == "holdout") & (d.seed.fillna(-1) == -1)].copy()


def main():
    panel = data.load_panel()
    tr = panel[data.temporal_train_mask(panel).to_numpy()]
    thr = metrics.outbreak_threshold(tr[["province", "y"]])

    mcs = pd.read_csv(config.MODELS_DIR / "mcs_by_horizon.csv")
    rows, preds = [], {}
    for h in config.HORIZONS:
        d = holdout(h)
        if d is None or not len(d):
            continue
        preds[h] = d.set_index(["province", "week_start"]).q50
        om = metrics.outbreak_metrics(d, thr)
        w = metrics.wis(d.y_true.to_numpy(float), d[QCOLS].to_numpy(float)).mean()
        base_in = mcs[(mcs.horizon == h) & (mcs.model.isin(BASELINES)) & (mcs.in_mcs_90)]
        rows.append({
            "horizon": h,
            "wis": float(w),
            "sensitivity": float(np.nanmean(om.sensitivity)),
            "precision": float(np.nanmean(om.precision)),
            "specificity": float(np.nanmean(om.specificity)),
            "median_lead_wk": float(np.nanmean(om.median_lead_wk)),
            "baseline_in_mcs": ", ".join(sorted(base_in.model)) if len(base_in) else "",
            "skillful": len(base_in) == 0,
        })
        print(f"  h{h}: WIS {w:.3f}  precision {np.nanmean(om.precision):.3f}  "
              f"sens {np.nanmean(om.sensitivity):.3f}", flush=True)

    df = pd.DataFrame(rows)
    corr = {}
    hs = sorted(preds)
    for a, b in zip(hs, hs[1:]):
        j = pd.concat([preds[a].rename("a"), preds[b].rename("b")], axis=1).dropna()
        corr[b] = float(np.corrcoef(j.a, j.b)[0, 1]) if len(j) > 2 else np.nan
    df["corr_with_prev_horizon"] = df.horizon.map(corr)
    df["actionable"] = df.skillful & (df.precision >= PRECISION_FLOOR)
    df.to_csv(config.MODELS_DIR / "horizon_choice.csv", index=False)

    print("\nhorizon evidence (deployed random forest, test period)")
    print(df.round(3).to_string(index=False))

    ceiling = df.loc[~df.skillful, "horizon"].min() if (~df.skillful).any() else None
    act = df.loc[df.actionable, "horizon"].tolist()
    print(f"\nfirst horizon at which a reference forecast enters the 90% model confidence set = "
          f"{int(ceiling) if ceiling==ceiling and ceiling is not None else 'none within 13'}")
    print(f"acceptable (no reference forecast in the set and mean alert precision >= {PRECISION_FLOOR}): h = {act}")
    print(f"deployed: h = {list(config.DEPLOYED_HORIZONS)}")
    dep = set(config.DEPLOYED_HORIZONS)
    print(f"  deployed horizons inside the acceptable range: {dep.issubset(set(act))}")
    hi = df[df.corr_with_prev_horizon > 0.98].horizon.tolist()
    print(f"  horizons nearly identical to the previous one (r > 0.98): {hi}")


if __name__ == "__main__":
    main()
