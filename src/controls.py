from __future__ import annotations
import numpy as np
import pandas as pd

CLIMATE = {"temp_mean": "Temperature", "total_precip_mm": "Rainfall", "rh_mean": "Humidity"}
DISEASES = {"y": "Dengue", "cf": "Chikungunya", "hfmd": "HFMD"}
MAX_LAG = 16
BOOT = 500
SEED = 42

NULL_BAND = 0.10

CF_OUTBREAK_YEARS = (2018, 2019, 2020)


def cf_sparsity(panel=None, outbreak_years=CF_OUTBREAK_YEARS):
    from src import data as panel_data
    p = panel_data.load_panel() if panel is None else panel
    ptr = p[panel_data.temporal_train_mask(p).to_numpy()]
    per = (ptr.groupby("province")
              .apply(lambda g: pd.Series({
                  "cf_nonzero_weeks": int((g["cf"] > 0).sum()),
                  "weeks": int(len(g)),
                  "cf_total": int(g["cf"].sum())}), include_groups=False)
              .reset_index())
    per["cf_nonzero_pct"] = (100 * per["cf_nonzero_weeks"] / per["weeks"]).round(1)
    total = float(ptr["cf"].sum())
    nat = {"zero_week_frac": float((ptr["cf"] == 0).mean()),
           "outbreak_years": tuple(outbreak_years),
           "outbreak_case_share": float(ptr[ptr.year.isin(outbreak_years)]["cf"].sum() / total),
           "median_nonzero_weeks": int(per["cf_nonzero_weeks"].median()),
           "provinces_under_20_nonzero_weeks": int((per["cf_nonzero_weeks"] < 20).sum())}
    return per, nat


def panel_series(p: pd.DataFrame) -> pd.DataFrame:
    d = p[["province", "week_start", "y", "cf", "hfmd", *CLIMATE]].copy()
    d["woy"] = d["week_start"].dt.isocalendar().week.astype(int)
    return d.sort_values(["province", "week_start"]).reset_index(drop=True)


def deseason_standardise(s: pd.Series, woy: pd.Series, prov: pd.Series, log: bool) -> pd.Series:
    x = np.log1p(s) if log else s.astype(float)
    anom = x - x.groupby([prov, woy]).transform("mean")
    return anom.groupby(prov).transform(
        lambda a: a / (a.std(ddof=0) if a.std(ddof=0) > 0 else 1.0)
    )


def build_anomalies(p: pd.DataFrame) -> pd.DataFrame:
    d = panel_series(p)
    for col, log in [("y", True), ("cf", True), ("hfmd", True),
                     ("temp_mean", False), ("total_precip_mm", False), ("rh_mean", False)]:
        d[f"z_{col}"] = deseason_standardise(d[col], d["woy"], d["province"], log)
        raw = np.log1p(d[col]) if log else d[col].astype(float)
        d[f"rawz_{col}"] = raw.groupby(d["province"]).transform(
            lambda a: (a - a.mean()) / (a.std(ddof=0) if a.std(ddof=0) > 0 else 1.0))
    return d


def pooled_corr(dz: np.ndarray, cz: np.ndarray) -> float:
    m = np.isfinite(dz) & np.isfinite(cz)
    if m.sum() < 30:
        return np.nan
    a, b = dz[m], cz[m]
    sa, sb = a.std(), b.std()
    if sa == 0 or sb == 0:
        return np.nan
    return float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb))


def lagged_arrays(d: pd.DataFrame, dcol: str, ccol: str, lag: int):
    dz, cz, pid = [], [], []
    for i, (_, g) in enumerate(d.groupby("province", sort=False)):
        dv = g[dcol].to_numpy()
        cv = g[ccol].to_numpy()
        if lag > 0:
            dv = dv[lag:]
            cv = cv[:-lag]
        dz.append(dv); cz.append(cv); pid.append(np.full(len(dv), i))
    return np.concatenate(dz), np.concatenate(cz), np.concatenate(pid)


def lag_profile(d: pd.DataFrame, disease: str, climate: str, deseason: bool):
    pre = "z_" if deseason else "rawz_"
    rows = []
    for L in range(MAX_LAG + 1):
        dz, cz, _ = lagged_arrays(d, pre + disease, pre + climate, L)
        rows.append({"lag": L, "r": pooled_corr(dz, cz)})
    return pd.DataFrame(rows)


def peak_with_ci(d: pd.DataFrame, disease: str, climate: str, deseason: bool, rng: np.random.Generator):
    prof = lag_profile(d, disease, climate, deseason)
    peak = prof.iloc[prof["r"].abs().idxmax()]
    L = int(peak["lag"])
    pre = "z_" if deseason else "rawz_"
    dz, cz, pid = lagged_arrays(d, pre + disease, pre + climate, L)
    provs = np.unique(pid)
    idx = {pv: np.where(pid == pv)[0] for pv in provs}
    boots = np.empty(BOOT)
    for b in range(BOOT):
        samp = rng.choice(provs, size=len(provs), replace=True)
        sel = np.concatenate([idx[pv] for pv in samp])
        boots[b] = pooled_corr(dz[sel], cz[sel])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"disease": DISEASES[disease], "climate": CLIMATE[climate], "peak_lag": L,
            "r": float(peak["r"]), "ci_lo": float(lo), "ci_hi": float(hi),
            "ci_excludes_0": bool(lo > 0 or hi < 0), "negligible": bool(abs(peak["r"]) < NULL_BAND)}


def lag_profile_ci(d: pd.DataFrame, disease: str, climate: str, deseason: bool,
                   rng: np.random.Generator, boot: int = BOOT) -> pd.DataFrame:
    pre = "z_" if deseason else "rawz_"
    rows = []
    for L in range(MAX_LAG + 1):
        dz, cz, pid = lagged_arrays(d, pre + disease, pre + climate, L)
        provs = np.unique(pid)
        idx = {pv: np.where(pid == pv)[0] for pv in provs}
        r = pooled_corr(dz, cz)
        bt = np.empty(boot)
        for b in range(boot):
            sel = np.concatenate([idx[pv] for pv in rng.choice(provs, len(provs), True)])
            bt[b] = pooled_corr(dz[sel], cz[sel])
        lo, hi = np.nanpercentile(bt, [2.5, 97.5])
        rows.append({"lag": L, "r": r, "lo": float(lo), "hi": float(hi),
                     "disease": DISEASES[disease], "climate": CLIMATE[climate], "deseason": deseason})
    return pd.DataFrame(rows)


def summary_table(d: pd.DataFrame, deseason: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    return pd.DataFrame([peak_with_ci(d, dis, cl, deseason, rng)
                         for dis in DISEASES for cl in CLIMATE])


def xcorr_pairs(d: pd.DataFrame, acol: str, bcol: str, lag: int):
    A, B, P = [], [], []
    for i, (_, g) in enumerate(d.groupby("province", sort=False)):
        a = g[acol].to_numpy(); b = g[bcol].to_numpy()
        if lag > 0:
            a, b = a[lag:], b[:-lag]
        elif lag < 0:
            k = -lag; a, b = a[:-k], b[k:]
        A.append(a); B.append(b); P.append(np.full(len(a), i))
    x, y, pid = np.concatenate(A), np.concatenate(B), np.concatenate(P)
    m = np.isfinite(x) & np.isfinite(y)
    return x[m], y[m], pid[m]


def disease_comovement(d: pd.DataFrame, control: str, rng: np.random.Generator,
                       lags=range(-8, 9), boot: int = 300) -> pd.DataFrame:
    rows = []
    for L in lags:
        x, y, pid = xcorr_pairs(d, "z_y", f"z_{control}", L)
        r = float(np.corrcoef(x, y)[0, 1])
        provs = np.unique(pid)
        idx = {q: np.where(pid == q)[0] for q in provs}
        bt = np.empty(boot)
        for b in range(boot):
            sel = np.concatenate([idx[q] for q in rng.choice(provs, len(provs), True)])
            bt[b] = np.corrcoef(x[sel], y[sel])[0, 1]
        lo, hi = np.nanpercentile(bt, [2.5, 97.5])
        rows.append({"control": DISEASES[control], "lag": int(L), "r": r,
                     "ci_lo": float(lo), "ci_hi": float(hi),
                     "ci_excludes_0": bool(lo > 0 or hi < 0),
                     "negligible": bool(abs(r) < NULL_BAND)})
    return pd.DataFrame(rows)


def comovement_asymmetry(prof: pd.DataFrame) -> dict:
    lead = prof[prof.lag > 0]["r"].mean()
    lag_weeks = prof[prof.lag < 0]["r"].mean()
    return {"control": prof["control"].iloc[0],
            "mean_r_control_leads": float(lead), "mean_r_dengue_leads": float(lag_weeks),
            "asymmetry": float(lead - lag_weeks),
            "peak_lag": int(prof.iloc[prof["r"].abs().idxmax()]["lag"]),
            "peak_r": float(prof.iloc[prof["r"].abs().idxmax()]["r"])}


def negative_control_outcome_model(d: pd.DataFrame, already_training_only: bool = False):
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    feats = []
    dd = d.copy()
    for ccol in CLIMATE:
        for L in range(MAX_LAG + 1):
            name = f"{ccol}_l{L}"
            dd[name] = dd.groupby("province")[f"z_{ccol}"].shift(L)
            feats.append(name)
    from src import config
    from src import data as panel_data
    if not already_training_only:
        dd = dd[panel_data.temporal_train_mask(dd, frac=1.0 - config.HOLDOUT_FRAC).to_numpy()].copy()

    dd["week_rank"] = dd["week_start"].rank(method="dense").astype(int)
    cut = dd["week_rank"].quantile(0.8)
    out = {}
    with np.errstate(all="ignore"):
        for dis in DISEASES:
            sub = dd[["week_rank", f"z_{dis}", *feats]].dropna()
            tr, te = sub[sub.week_rank <= cut], sub[sub.week_rank > cut]
            m = Ridge(alpha=10.0).fit(tr[feats], tr[f"z_{dis}"])
            out[DISEASES[dis]] = {"test_r2": float(r2_score(te[f"z_{dis}"], m.predict(te[feats]))),
                                  "n_train": len(tr), "n_test": len(te)}
    return out
