import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import json
import numpy as np
import pandas as pd
from src import models, config, run_phase3
from scripts.figures import figures, style

HORIZON = 1
N_BG = 3000
N_GRID = 41
N_BOOT = 300
RUG_N = 140
DRIVERS = {
    "temp_mean": None, "rh_mean": None, "total_precip_mm": None,
}


def main():
    rng = np.random.default_rng(config.SEED)
    train, _, feats = run_phase3.prepare(HORIZON)
    params = json.loads((config.MODELS_DIR / f"phase3_work/tune_random_forest_h{HORIZON}.json").read_text())["params"]
    print(f"refit the random forest (log1p, deployed settings) on {len(train)} training rows, h{HORIZON} ...", flush=True)
    m = models.RandomForestModel(HORIZON, "log1p", params).fit(train, feats)

    bg = train.iloc[rng.choice(len(train), min(N_BG, len(train)), replace=False)].reset_index(drop=True)
    rows, rug_rows = [], []
    tps = {}
    for drv in DRIVERS:
        lags = [f for f in feats if f.startswith(drv)]
        rep = f"{drv}_lag_1" if f"{drv}_lag_1" in feats else lags[0]
        obs = train[rep].to_numpy(float)
        obs = obs[np.isfinite(obs)]
        lo_x, hi_x = np.percentile(obs, [1, 99])
        grid = np.linspace(lo_x, hi_x, N_GRID)
        median_x = float(np.median(obs))

        M = np.empty((N_GRID, len(bg)))
        for gi, x in enumerate(grid):
            f = bg.copy()
            for c in lags:
                f[c] = x
            M[gi] = np.log1p(m.predict(f, feats))
        pdp = M.mean(axis=1)
        c0 = float(np.interp(median_x, grid, pdp))
        pdp_c = pdp - c0
        boot = np.empty((N_BOOT, N_GRID))
        for b in range(N_BOOT):
            idx = rng.integers(0, len(bg), len(bg))
            boot[b] = M[:, idx].mean(axis=1) - c0
        lo = np.percentile(boot, 2.5, axis=0)
        hi = np.percentile(boot, 97.5, axis=0)
        for gi, x in enumerate(grid):
            rows.append({"driver": drv, "x_physical": float(x), "effect": float(pdp_c[gi]),
                         "lo": float(lo[gi]), "hi": float(hi[gi])})
        tps[drv] = float(grid[int(np.argmax(pdp_c))])
        samp = obs[rng.choice(len(obs), min(RUG_N, len(obs)), replace=False)]
        for v in samp:
            rug_rows.append({"driver": drv, "value": float(v)})
        print(f"{drv}: grid [{lo_x:.1f}, {hi_x:.1f}], peak effect at x={tps[drv]:.1f}", flush=True)

    pd.DataFrame(rows).to_csv(config.MODELS_DIR / "pdp_exposure_response.csv", index=False)
    pd.DataFrame(rug_rows).to_csv(config.MODELS_DIR / "pdp_rug.csv", index=False)

    rain = train["total_precip_mm_lag_2"].to_numpy(float); rain = rain[np.isfinite(rain)]
    print(f"rainfall turning point ~ {tps['total_precip_mm']:.0f} mm; "
          f"{100*np.mean(rain>130):.1f}% of weeks > 130 mm, {100*np.mean(rain>200):.2f}% > 200 mm")
    print("wrote models/pdp_exposure_response.csv + models/pdp_rug.csv")

    fig = figures.fig08_exposure_response(pd.DataFrame(rows), pd.DataFrame(rug_rows))
    style.save(fig, "f08_exposure_response")
    print("wrote figures/main/pdf,png/f08_exposure_response")

    rlags = [f for f in feats if f.startswith("total_precip_mm")]
    robs = train["total_precip_mm_lag_2"].to_numpy(float); robs = robs[np.isfinite(robs)]
    rgrid = np.linspace(*np.percentile(robs, [1, 99]), N_GRID)
    rx0 = float(np.median(robs))

    def rain_curve(frame):
        M = np.empty((N_GRID, len(frame)))
        for gi, x in enumerate(rgrid):
            f = frame.copy()
            for c in rlags:
                f[c] = x
            M[gi] = np.log1p(m.predict(f, feats))
        cur = M.mean(axis=1)
        return cur - np.interp(rx0, rgrid, cur)

    prov_rows = []
    for prov, gp in train.groupby("province"):
        cur = rain_curve(gp)
        for gi, x in enumerate(rgrid):
            prov_rows.append({"province": prov, "x_physical": float(x), "effect": float(cur[gi])})
    allc = rain_curve(bg)
    for gi, x in enumerate(rgrid):
        prov_rows.append({"province": "__all__", "x_physical": float(x), "effect": float(allc[gi])})
    pd.DataFrame(prov_rows).to_csv(config.MODELS_DIR / "pdp_rainfall_by_province.csv", index=False)
    print(f"wrote models/pdp_rainfall_by_province.csv ({len(prov_rows)} rows, 77 provinces + all)")


if __name__ == "__main__":
    main()
