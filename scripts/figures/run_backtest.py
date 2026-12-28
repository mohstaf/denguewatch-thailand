import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import json
import time
import numpy as np
import pandas as pd
from src import data, features, models, config

H = 1
SCORE_WEEKS = 26
DEPTHS = [1, 2, 3, 4, 5]
ORIGINS = [pd.Timestamp(t) for t in ("2021-01-04", "2021-07-05", "2022-01-03",
                                      "2022-07-04", "2023-01-02")]


def main():
    t0 = time.time()
    panel = data.load_panel()
    fs = features.build_features(panel, horizon=H)
    frame = fs.frame.dropna(subset=["y_lag_1"]).reset_index(drop=True)
    feats = fs.features
    ws = pd.to_datetime(frame["week_start"])
    params = json.loads((config.MODELS_DIR / f"phase3_work/tune_random_forest_h{H}.json").read_text())["params"]
    hold_start = pd.Timestamp("2024-01-01")

    rows = []
    for origin in ORIGINS:
        score_end = origin + pd.Timedelta(weeks=SCORE_WEEKS)
        assert score_end <= hold_start, f"origin {origin.date()} would score weeks in the test period"
        score = frame[(ws >= origin) & (ws < score_end)]
        for D in DEPTHS:
            tr = frame[(ws >= origin - pd.Timedelta(weeks=52 * D)) & (ws < origin)]
            tr = models.purge_for_holdout(tr, score, H)
            m = models.RandomForestModel(H, "log1p", params).fit(tr, feats)
            q50 = m.predict_quantiles(score, feats)[:, models.QUANTILE_LEVELS.index(0.50)]
            mae = float(np.mean(np.abs(score["y"].to_numpy(float) - q50)))
            rows.append({"depth_years": D, "origin": origin.date().isoformat(), "mae": mae,
                         "n_train": int(len(tr)), "n_score": int(len(score))})
        print(f"  origin {origin.date()} ({len(score)} scored wk): "
              f"MAE by depth {[round(r['mae'],2) for r in rows if r['origin']==origin.date().isoformat()]}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(config.MODELS_DIR / "backtest_depth_mae.csv", index=False)
    print(f"\nrolling-origin depth backtest (training-only, {len(ORIGINS)} origins, h{H})")
    summ = df.groupby("depth_years")["mae"].agg(["mean", "std", "count"])
    for D, r in summ.iterrows():
        print(f"  depth {D} yr: MAE {r['mean']:.3f} ± {r['std']:.3f}  (n={int(r['count'])} origins)")
    piv = df.pivot(index="origin", columns="depth_years", values="mae")
    deep, shallow = piv[DEPTHS[-1]], piv[DEPTHS[0]]
    n_better = int((deep <= shallow + 1e-9).sum())
    print(f"  mean MAE falls {summ['mean'].iloc[0]:.2f}: {summ['mean'].iloc[-1]:.2f} over depths "
          f"{DEPTHS[0]}-{DEPTHS[-1]}; deeper (D{DEPTHS[-1]}) <= shallow (D{DEPTHS[0]}) at "
          f"{n_better}/{len(piv)} origins (median improvement {float((shallow-deep).median()):+.2f}).")

    print(f"done in {(time.time()-t0)/60:.1f} min; wrote models/backtest_depth_mae.csv")


if __name__ == "__main__":
    main()
