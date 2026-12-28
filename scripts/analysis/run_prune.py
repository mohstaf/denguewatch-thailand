import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import json
import time
import numpy as np
import pandas as pd
from src import data, features, models, config, metrics

HORIZONS = [1, 7, 13]
DM = "random_forest"


def group_of(f):
    if f.startswith("y_lag") or f == "y_prioryear":
        return "Autoregressive"
    if f.startswith("temp_mean"):
        return "Temperature"
    if f.startswith("total_precip"):
        return "Precipitation"
    if f.startswith("rh_mean"):
        return "Humidity"
    if f.startswith(("sin", "cos")):
        return "Seasonal"
    return "Context"


def groups_of(feats):
    g = {}
    for f in feats:
        g.setdefault(group_of(f), []).append(f)
    return g


def prepare_selected(h):
    panel = data.load_panel()
    fs = features.build_features(panel, horizon=h)
    frame = fs.frame.copy()
    frame["is_train"] = data.temporal_train_mask(panel).to_numpy()
    frame = frame.dropna(subset=["y_lag_1"]).reset_index(drop=True)
    train = frame[frame["is_train"]].reset_index(drop=True)
    return train, list(fs.features)


def oof_wis(train, feats, h, params):
    folds = models.folds_for_horizon(train["week_start"], h)
    losses = []
    for tri, vai in folds:
        Ftr, Fva = train.iloc[tri], train.iloc[vai]
        m = models.RandomForestModel(h, "log1p", params).fit(Ftr, feats)
        q = m.predict_quantiles(Fva, feats)
        losses.append(metrics.wis(Fva["y"].to_numpy(float), q))
    return float(np.mean(np.concatenate(losses)))


def rank_groups_by_shap(h, groups, shap):
    s = shap[shap.horizon == h].set_index("feature")["mean_abs_shap"]
    return sorted(groups.keys(), key=lambda gn: float(sum(s.get(f, 0.0) for f in groups[gn])))


def main():
    t0 = time.time()
    shap = pd.read_csv(config.MODELS_DIR / "shap_feature_importance.csv")
    back_rows, logo_rows = [], []
    full_by_h = {}
    for h in HORIZONS:
        train, committed = prepare_selected(h)
        params = json.loads((config.MODELS_DIR / f"phase3_work/tune_{DM}_h{h}.json").read_text())["params"]
        groups = groups_of(committed)
        full_wis = oof_wis(train, committed, h, params)
        full_by_h[h] = full_wis

        order = rank_groups_by_shap(h, groups, shap)
        retained = list(groups.keys())
        back_rows.append({"horizon": h, "step": 0, "n_groups_retained": len(retained),
                          "group_removed": "(none)", "groups_retained": "+".join(retained),
                          "oof_wis": full_wis, "delta_vs_full": 0.0, "pct_of_full": 0.0})
        print(f"  h{h:2d}  all {len(retained)} groups, out-of-fold WIS {full_wis:.4f}", flush=True)
        for gname in order[:-1]:
            retained.remove(gname)
            feats = [f for gn in retained for f in groups[gn]]
            w = oof_wis(train, feats, h, params)
            d = w - full_wis
            back_rows.append({"horizon": h, "step": len(groups) - len(retained), "n_groups_retained": len(retained),
                              "group_removed": gname, "groups_retained": "+".join(retained),
                              "oof_wis": w, "delta_vs_full": d, "pct_of_full": 100.0 * d / full_wis})
            print(f"  h{h:2d}  drop {gname:14s}: {len(retained)} groups, out-of-fold WIS {w:.4f}  "
                  f"Δ {d:+.4f} ({100*d/full_wis:+.1f}% of full)", flush=True)

        for gname in groups:
            feats = [f for gn in groups if gn != gname for f in groups[gn]]
            w = oof_wis(train, feats, h, params)
            d = w - full_wis
            logo_rows.append({"horizon": h, "group_dropped": gname, "oof_wis": w,
                              "delta_vs_full": d, "pct_of_full": 100.0 * d / full_wis})
            print(f"  h{h:2d}  without {gname:14s} out-of-fold WIS {w:.4f}  Δ {d:+.4f} ({100*d/full_wis:+.1f}% of full)", flush=True)

    pd.DataFrame(back_rows).to_csv(config.MODELS_DIR / "prune_backward_oof_wis.csv", index=False)
    logo = pd.DataFrame(logo_rows)
    logo.to_csv(config.MODELS_DIR / "prune_logo_oof_wis.csv", index=False)

    noise = 0.01 * np.mean(list(full_by_h.values()))
    print("\npredictor groups (each predictor group removed in turn; a group is kept if removing it raises "
          "the out-of-fold WIS by more than about 1% at any horizon)")
    for gname, sub in logo.groupby("group_dropped"):
        mx = sub["delta_vs_full"].max()
        decision = "keep" if mx > noise else "can be removed"
        rng = f"Δ {sub.delta_vs_full.min():+.3f}..{sub.delta_vs_full.max():+.3f} ({sub.pct_of_full.min():+.1f}..{sub.pct_of_full.max():+.1f}%)"
        print(f"  -{gname:14s} {rng:38s}: {decision}")
    print(f"\ndone in {(time.time()-t0)/60:.1f} min; wrote prune_backward_oof_wis.csv + prune_logo_oof_wis.csv")


if __name__ == "__main__":
    main()
