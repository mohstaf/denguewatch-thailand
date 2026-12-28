import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import json
import time
import numpy as np
import pandas as pd
from src import data, features, models, config

H = 1


def prep(neighbour=False):
    panel = data.load_panel()
    fs = features.build_features(panel, horizon=H, neighbour=neighbour)
    frame = fs.frame.copy()
    frame["is_train"] = data.temporal_train_mask(panel).to_numpy()
    frame = frame.dropna(subset=["y_lag_1"]).reset_index(drop=True)
    frame = frame.merge(panel[["province", "week_start", "df", "dhf"]], on=["province", "week_start"], how="left")
    sf = pd.read_csv(config.MODELS_DIR / "surveillance_flags.csv")
    frame = frame.merge(sf[["province", "year", "week", "any_flag"]], on=["province", "year", "week"], how="left")
    frame["any_flag"] = frame["any_flag"].fillna(False)
    train = frame[frame["is_train"]].reset_index(drop=True)
    holdout = frame[~frame["is_train"]].reset_index(drop=True)
    return train, holdout, fs.features


def fit_predict(train, holdout, feats, params, ycol="y"):
    tr = models.purge_for_holdout(train, holdout, H).copy()
    if ycol != "y":
        tr["y"] = tr[ycol].to_numpy()
    m = models.RandomForestModel(H, "log1p", params).fit(tr, feats)
    return m.predict_quantiles(holdout, feats)[:, models.QUANTILE_LEVELS.index(0.50)]


def mae_by_prov(prov, y_true, y_pred):
    return (pd.DataFrame({"p": np.asarray(prov), "ae": np.abs(np.asarray(y_true) - np.asarray(y_pred))})
            .groupby("p")["ae"].mean())


def main():
    t0 = time.time()
    params = json.loads((config.MODELS_DIR / f"phase3_work/tune_random_forest_h{H}.json").read_text())["params"]
    train, holdout, feats = prep()

    yb = fit_predict(train, holdout, feats, params)
    base = mae_by_prov(holdout["province"], holdout["y"], yb)
    print(f"national median MAE {base.median():.3f}", flush=True)

    out = [{"perturbation": "committed (baseline)", "national_median_mae": float(base.median()),
            "national_median_delta": 0.0, "morans_i": np.nan}]

    train_a = train.copy(); train_a["y_dfdhf"] = train_a["df"] + train_a["dhf"]
    ya = fit_predict(train_a, holdout, feats, params, ycol="y_dfdhf")
    mae_a = mae_by_prov(holdout["province"], holdout["df"] + holdout["dhf"], ya)
    print(f"target without dengue shock syndrome: national median MAE {mae_a.median():.3f} (baseline target includes 0.9% DSS)", flush=True)
    out.append({"perturbation": "target = df + dhf (drop DSS)", "national_median_mae": float(mae_a.median()),
                "national_median_delta": float((mae_a - base).median()), "morans_i": np.nan})

    feats_b = [f for f in feats if not f.startswith("pandemic")]
    yb2 = fit_predict(train, holdout, feats_b, params)
    mae_b = mae_by_prov(holdout["province"], holdout["y"], yb2)
    print(f"drop pandemic_phase: Δ median MAE {(mae_b-base).median():+.3f}", flush=True)
    out.append({"perturbation": "drop pandemic_phase", "national_median_mae": float(mae_b.median()),
                "national_median_delta": float((mae_b - base).median()), "morans_i": np.nan})

    train_c = train[~train["any_flag"].astype(bool)].reset_index(drop=True)
    yc = fit_predict(train_c, holdout, feats, params)
    mae_c = mae_by_prov(holdout["province"], holdout["y"], yc)
    print(f"drop flagged weeks ({int(train['any_flag'].sum())} of {len(train)}): "
          f"Δ median MAE {(mae_c-base).median():+.3f}", flush=True)
    out.append({"perturbation": "drop surveillance-flagged weeks", "national_median_mae": float(mae_c.median()),
                "national_median_delta": float((mae_c - base).median()), "morans_i": np.nan})

    train_d, holdout_d, _ = prep(neighbour=True)
    feats_d = list(feats) + ["y_neighbor_lag"]
    yd = fit_predict(train_d, holdout_d, feats_d, params)
    mae_d = mae_by_prov(holdout_d["province"], holdout_d["y"], yd)
    resid_by_prov = (pd.DataFrame({"p": holdout["province"].to_numpy(),
                                   "r": (holdout["y"].to_numpy() - yb)})
                     .groupby("p")["r"].mean())
    mi = features.morans_i(resid_by_prov)
    mi_val = float(mi[0] if isinstance(mi, (tuple, list)) else mi)
    print(f"+ gravity neighbour: Δ median MAE {(mae_d-base).median():+.3f}; "
          f"Moran's I of baseline residuals = {mi_val:+.3f}", flush=True)
    out.append({"perturbation": "+ gravity neighbour", "national_median_mae": float(mae_d.median()),
                "national_median_delta": float((mae_d - base.reindex(mae_d.index)).median()),
                "morans_i": mi_val})

    df = pd.DataFrame(out)
    df.to_csv(config.MODELS_DIR / "sensitivity_mae.csv", index=False)
    print("\nsensitivity analyses (test period, h=1; change from the fitted model)")
    print(df.to_string(index=False))
    print(f"\ndone in {(time.time()-t0)/60:.1f} min; wrote models/sensitivity_mae.csv")


if __name__ == "__main__":
    main()
