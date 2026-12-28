from __future__ import annotations

import numpy as np
import pandas as pd

from src import controls as C

DRIVERS = ["temp_mean", "rh_mean", "total_precip_mm"]
MAX_LAG = 16
SEED = 42


def anomaly_panel(panel: pd.DataFrame, training_only: bool = True) -> pd.DataFrame:
    if training_only:
        from src import data as panel_data
        panel = panel[panel_data.temporal_train_mask(panel).to_numpy()].copy()
    return C.build_anomalies(panel)


def lag_pairs(d: pd.DataFrame, disease_col: str, driver_col: str, lag: int):
    dz, cz = [], []
    for _, g in d.groupby("province", sort=False):
        a = g[disease_col].to_numpy(); b = g[driver_col].to_numpy()
        if lag > 0:
            a, b = a[lag:], b[:-lag]
        dz.append(a); cz.append(b)
    x, y = np.concatenate(dz), np.concatenate(cz)
    m = np.isfinite(x) & np.isfinite(y)
    return x[m], y[m]


def linear_profile(d: pd.DataFrame, driver: str, max_lag: int = MAX_LAG,
                   disease: str = "y") -> pd.DataFrame:
    rows = []
    for L in range(max_lag + 1):
        x, y = lag_pairs(d, f"z_{disease}", f"z_{driver}", L)
        rows.append({"lag": L, "r": float(np.corrcoef(x, y)[0, 1])})
    return pd.DataFrame(rows)


def decile_shape(d: pd.DataFrame, driver: str, lag: int, n_bins: int = 10,
                 disease: str = "y") -> pd.DataFrame:
    x, y = lag_pairs(d, f"z_{disease}", f"z_{driver}", lag)
    q = pd.qcut(y, n_bins, labels=False, duplicates="drop")
    g = pd.DataFrame({"decile": q, "anom": x, "drv": y}).groupby("decile")
    out = g.agg(mean_dengue_anom=("anom", "mean"), se=("anom", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
                driver_mid=("drv", "median"), n=("anom", "size")).reset_index()
    out["lag"] = lag
    out["driver"] = driver
    return out


def peak_lag_by_province(d: pd.DataFrame, drivers=None, max_lag: int = MAX_LAG):
    drivers = drivers or DRIVERS
    per_rows, dist_rows = [], []
    provs = d["province"].unique()
    for drv in drivers:
        zcol = f"z_{drv}"
        peaks = {}
        for prov in provs:
            g = d[d["province"] == prov]
            best_lag, best_r = 0, 0.0
            for L in range(max_lag + 1):
                a = g["z_y"].to_numpy(); b = g[zcol].to_numpy()
                if L > 0:
                    a, b = a[L:], b[:-L]
                m = np.isfinite(a) & np.isfinite(b)
                if m.sum() < 10:
                    continue
                r = float(np.corrcoef(a[m], b[m])[0, 1])
                if abs(r) > abs(best_r):
                    best_lag, best_r = L, r
            peaks[prov] = (best_lag, best_r)
            per_rows.append({"province": prov, "driver": drv,
                             "peak_lag": best_lag, "peak_r": round(best_r, 4)})
        lags = np.array([v[0] for v in peaks.values()])
        for L in range(max_lag + 1):
            dist_rows.append({"driver": drv, "lag": L,
                              "n_provinces": int((lags == L).sum())})
        dist_rows.append({"driver": drv, "lag": "MEDIAN",
                          "n_provinces": float(np.median(lags))})
    return pd.DataFrame(per_rows), pd.DataFrame(dist_rows)
