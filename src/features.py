from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from src import config, data

Y_LAGS = config.Y_LAGS
Y_LAGS_CANDIDATE = config.Y_LAGS_CANDIDATE
CLIMATE_LAGS = config.CLIMATE_LAGS
N_HARMONICS = config.N_HARMONICS
CATEGORICAL = config.CATEGORICAL

K_NEIGHBOURS = 5

ID_COLS = ["province", "p_code", "year", "week", "week_start", "population", "y"]


@dataclass
class FeatureSet:
    frame: pd.DataFrame
    features: list
    categorical: list
    horizon: int

    @property
    def X(self) -> pd.DataFrame:
        return self.frame[self.features]

    @property
    def y(self) -> pd.Series:
        return self.frame["y"]

    @property
    def offset(self) -> pd.Series:
        return np.log(self.frame[config.POP_OFFSET].astype(float))


def centroids():
    co = data.province_coords().set_index("province")
    return (co.index.to_numpy(),
            np.radians(co["centroid_lat"].to_numpy()),
            np.radians(co["centroid_lon"].to_numpy()))


def haversine(lat, lon, i):
    dlat = lat - lat[i]; dlon = lon - lon[i]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[i]) * np.cos(lat) * np.sin(dlon / 2) ** 2
    return 2 * np.arcsin(np.sqrt(a))


def neighbours(k: int = K_NEIGHBOURS) -> dict:
    provs, lat, lon = centroids()
    out = {}
    for i, p in enumerate(provs):
        dist = haversine(lat, lon, i)
        out[p] = provs[np.argsort(dist)[1:k + 1]].tolist()
    return out


def gravity_weights(pop: pd.Series) -> pd.DataFrame:
    provs, lat, lon = centroids()
    popv = pop.reindex(provs).to_numpy(float)
    n = len(provs); W = np.zeros((n, n))
    for i in range(n):
        dist = haversine(lat, lon, i)
        w = popv / np.maximum(dist, 1e-9) ** 2
        w[i] = 0.0
        s = w.sum()
        W[i] = w / s if s > 0 else 0.0
    return pd.DataFrame(W, index=provs, columns=provs)


def add_neighbour_lag(fs: FeatureSet, pop: pd.Series | None = None) -> FeatureSet:
    if pop is None:
        pop = fs.frame.groupby("province")["population"].first()
    W = gravity_weights(pop)
    wide = fs.frame.pivot_table(index="week_start", columns="province", values="y_lag_1")
    provs = [p for p in wide.columns if p in W.index]
    Wm = W.loc[provs, provs].to_numpy()
    popv = pop.reindex(provs).to_numpy(float)
    R = wide[provs].to_numpy() / popv * 1e5
    M = ~np.isnan(R)
    num = np.nan_to_num(R) @ Wm.T
    den = M.astype(float) @ Wm.T
    with np.errstate(invalid="ignore", divide="ignore"):
        vals = np.where(den > 0, num / den, np.nan)
    nbr = pd.DataFrame(vals, index=wide.index, columns=provs)
    long = nbr.reset_index().melt("week_start", var_name="province", value_name="y_neighbor_lag")
    merged = fs.frame[["province", "week_start"]].merge(long, on=["province", "week_start"], how="left")
    fs.frame["y_neighbor_lag"] = merged["y_neighbor_lag"].to_numpy()
    if "y_neighbor_lag" not in fs.features:
        fs.features.append("y_neighbor_lag")
    return fs


def morans_i(resid_by_prov: pd.Series, k: int = K_NEIGHBOURS):
    nb = neighbours(k)
    provs = [p for p in resid_by_prov.index if p in nb]
    x = resid_by_prov.loc[provs].to_numpy(float)
    x = x - x.mean()
    idx = {p: i for i, p in enumerate(provs)}
    n = len(provs); W = np.zeros((n, n))
    for p in provs:
        for q in nb[p]:
            if q in idx:
                W[idx[p], idx[q]] = 1.0
    rs = W.sum(1, keepdims=True); W = np.divide(W, rs, out=np.zeros_like(W), where=rs > 0)
    S0 = W.sum()
    num = float(x @ W @ x); den = float(x @ x)
    return (n / S0) * (num / den) if den > 0 and S0 > 0 else np.nan


def build_features(df: pd.DataFrame, horizon: int = 1,
                   y_lag_candidates: bool = False,
                   neighbour: bool = False) -> FeatureSet:
    d = df.sort_values(["province", "week_start"]).reset_index(drop=True).copy()
    g = d.groupby("province", sort=False)
    off = horizon - 1
    feats: list[str] = []

    def add(name, series):
        d[name] = series.values if hasattr(series, "values") else series
        feats.append(name)

    def gshift(col, n):
        return g[col].shift(n)

    lags = list(Y_LAGS) + (list(Y_LAGS_CANDIDATE) if y_lag_candidates else [])
    for k in lags:
        add(f"y_lag_{k}", gshift("y", off + k))

    if config.PRIOR_YEAR:
        prior = d[["province", "year", "week", "y"]].copy()
        prior["year"] += 1
        lookup = prior.set_index(["province", "year", "week"])["y"]
        idx = pd.MultiIndex.from_arrays([d["province"], d["year"], d["week"]])
        add("y_prioryear", lookup.reindex(idx).to_numpy())

    for col, klist in CLIMATE_LAGS.items():
        for k in klist:
            add(f"{col}_lag_{k}", gshift(col, off + k))

    frac = d["woy_frac"].to_numpy()
    for n in range(1, N_HARMONICS + 1):
        add(f"sin{n}", np.sin(2 * np.pi * n * frac))
        add(f"cos{n}", np.cos(2 * np.pi * n * frac))

    add("province_code", d["province_code"])
    add(config.DENSITY_COVARIATE, d[config.DENSITY_COVARIATE])

    ws = d["week_start"]
    add("pandemic_phase", pd.Series(
        pd.Categorical(
            np.select([ws < pd.Timestamp(config.PANDEMIC_START),
                       ws <= pd.Timestamp(config.PANDEMIC_END)],
                      config.PANDEMIC_LEVELS[:2], default=config.PANDEMIC_LEVELS[2]),
            categories=config.PANDEMIC_LEVELS),
        index=d.index))

    keep = [c for c in ID_COLS if c in d.columns] + feats
    fs = FeatureSet(frame=d[keep].copy(), features=feats,
                    categorical=[c for c in CATEGORICAL if c in feats], horizon=horizon)
    if neighbour:
        fs = add_neighbour_lag(fs)
    return fs


def date_boundary_test(df: pd.DataFrame, cutoff: str, horizon: int = 1, **kw) -> dict:
    builder = kw.pop("builder", None) or build_features
    cutoff = pd.Timestamp(cutoff)
    mask = df["week_start"] <= cutoff
    full = builder(df, horizon=horizon, **kw).frame
    trunc = builder(df[mask].copy(), horizon=horizon, **kw).frame

    cols = [c for c in full.columns if c not in ("province", "p_code", "week_start",
            "pandemic_phase", "province_code") and pd.api.types.is_numeric_dtype(full[c])]
    key = ["province", "week_start"]
    merged = full[full["week_start"] <= cutoff].merge(trunc, on=key, suffixes=("_full", "_trunc"))
    max_abs, worst = 0.0, None
    n_one_sided, worst_nan = 0, None
    for c in cols:
        a, b = merged[f"{c}_full"], merged[f"{c}_trunc"]
        one_sided = (a.isna() ^ b.isna())
        k = int(one_sided.sum())
        if k:
            n_one_sided += k
            if worst_nan is None:
                worst_nan = c
        cmp = ~(a.isna() | b.isna())
        if cmp.any():
            m = float((a[cmp] - b[cmp]).abs().max())
            if m > max_abs:
                max_abs, worst = m, c
    passed = bool(max_abs < 1e-9 and n_one_sided == 0)
    return {"passed": passed, "max_abs_diff": max_abs, "worst_feature": worst or worst_nan,
            "n_one_sided_nan": n_one_sided, "n_rows_checked": len(merged)}


ORIGIN_NEVER_BLANK = (
    "population",
    "pop_density",
)
ORIGIN_NOT_COMPARED = ORIGIN_NEVER_BLANK + (
    "y",
    "df", "dhf", "dss", "cf", "hfmd",
)


def origin_boundary_test(df: pd.DataFrame, as_of: str, horizon: int = 1, **kw) -> dict:
    builder = kw.pop("builder", None) or build_features
    A = pd.Timestamp(as_of)
    obs = [c for c in df.columns
           if c not in ORIGIN_NEVER_BLANK and pd.api.types.is_numeric_dtype(df[c])
           and c not in ("year", "week", "weeks_in_year", "woy_frac")]

    blanked = df.copy()
    future = blanked["week_start"] > A
    blanked.loc[future, obs] = np.nan

    full = builder(df, horizon=horizon, **kw).frame
    part = builder(blanked, horizon=horizon, **kw).frame

    row_order = full.groupby("province")["week_start"].rank(method="first").astype(int)
    origins = full.assign(order_key=row_order).merge(
        full.assign(order_key=row_order + horizon)[["province", "order_key", "week_start"]]
            .rename(columns={"week_start": "origin_week"}),
        on=["province", "order_key"], how="left")
    scope = (origins["origin_week"].isna() | (origins["origin_week"] <= A)).to_numpy()
    cols = [c for c in full.columns
            if c not in ("province", "p_code", "week_start", "pandemic_phase", "province_code")
            and c not in ORIGIN_NOT_COMPARED and pd.api.types.is_numeric_dtype(full[c])]
    key = ["province", "week_start"]
    m = full[scope].merge(part, on=key, suffixes=("_full", "_part"))

    max_abs, worst, n_one_sided, worst_nan = 0.0, None, 0, None
    for c in cols:
        a, b = m.get(f"{c}_full"), m.get(f"{c}_part")
        if a is None or b is None:
            continue
        k = int((a.isna() ^ b.isna()).sum())
        if k:
            n_one_sided += k
            worst_nan = worst_nan or c
        cmp = ~(a.isna() | b.isna())
        if cmp.any():
            v = float((a[cmp] - b[cmp]).abs().max())
            if v > max_abs:
                max_abs, worst = v, c
    passed = bool(max_abs < 1e-9 and n_one_sided == 0)
    return {"passed": passed, "max_abs_diff": max_abs, "worst_feature": worst or worst_nan,
            "n_one_sided_nan": n_one_sided, "n_rows_checked": len(m)}


def date_boundary_selftest(df: pd.DataFrame, cutoff: str = "2023-06-30", horizon: int = 4) -> dict:
    def leaky_builder(frame, horizon, **kw):
        f = frame.sort_values(["province", "week_start"]).reset_index(drop=True)
        fs = build_features(f, horizon=horizon, **kw)
        fs.frame["y_lead_1"] = f.groupby("province")["y"].shift(-1).to_numpy()
        fs.features.append("y_lead_1")
        return fs

    res = date_boundary_test(df, cutoff=cutoff, horizon=horizon, builder=leaky_builder)
    return {"leak_detected": (res["passed"] is False),
            "test_result": res}


def feature_shuffle_test(fs: FeatureSet, n_splits: int = 3, seed: int = 0) -> dict:
    import lightgbm as lgb
    from sklearn.metrics import r2_score

    frame = fs.frame.dropna(subset=fs.features + ["y"]).reset_index(drop=True)
    frame = frame.sort_values("week_start").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    y_shuf = frame["y"].to_numpy().copy()
    rng.shuffle(y_shuf)

    X = frame[fs.features].copy()
    for c in fs.categorical:
        X[c] = X[c].astype("category")

    n = len(frame)
    bounds = np.linspace(0, n, n_splits + 2, dtype=int)
    r2s = []
    for i in range(1, n_splits + 1):
        if bounds[i + 1] - bounds[i] < 50:
            continue
        m = lgb.LGBMRegressor(n_estimators=120, num_leaves=31, learning_rate=0.05,
                              subsample=0.8, colsample_bytree=0.8, verbose=-1)
        m.fit(X.iloc[slice(0, bounds[i])], y_shuf[slice(0, bounds[i])],
              categorical_feature=fs.categorical)
        pred = m.predict(X.iloc[slice(bounds[i], bounds[i + 1])])
        r2s.append(r2_score(y_shuf[slice(bounds[i], bounds[i + 1])], pred))
    mean_r2 = float(np.mean(r2s)) if r2s else np.nan
    return {"passed": mean_r2 < 0.05, "mean_r2_on_shuffled_target": mean_r2,
            "fold_r2": [round(r, 4) for r in r2s]}
