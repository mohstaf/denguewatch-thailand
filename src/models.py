from __future__ import annotations

import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU",
               "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)

import sys
assert "torch" not in sys.modules, "models.py must not import torch; the neural networks are trained by nn_trainer"

from pathlib import Path
import numpy as np
import pandas as pd

from src import config

ROOT = Path(__file__).resolve().parent.parent

CAT_NATIVE = list(config.CATEGORICAL)
QUANTILE_LEVELS = list(config.QUANTILE_LEVELS)
PRED_CAP = float(config.PRED_CAP)

DEEP_LAG_COLS = ["y_lag_8", "y_lag_12", "y_prioryear", "total_precip_mm_lag_12",
                 "temp_mean_lag_8", "rh_mean_lag_8"]


class TargetTransform:

    def __init__(self, kind: str):
        assert kind in ("log1p", "raw_offset"), kind
        self.kind = kind

    @property
    def uses_offset(self) -> bool:
        return self.kind == "raw_offset"

    def forward(self, y):
        y = np.asarray(y, dtype=float)
        return np.log1p(y) if self.kind == "log1p" else y

    def offset(self, population):
        return np.log(np.asarray(population, dtype=float))


def Xof(frame: pd.DataFrame, features: list) -> pd.DataFrame:
    return frame[features]

def as_category(X: pd.DataFrame, cats) -> pd.DataFrame:
    X = X.copy()
    for c in cats:
        if c in X.columns:
            X[c] = X[c].astype("category")
    return X


def finite_prep_fit(X: pd.DataFrame, cats):
    X = X.copy()
    ind = [c for c in DEEP_LAG_COLS if c in X.columns]
    for c in ind:
        X[f"{c}__isna"] = X[c].isna().astype("float32")
    maps = {}
    for c in cats:
        if c in X.columns:
            levels = pd.Index(sorted(pd.Series(X[c].astype(str).unique())))
            maps[c] = {v: i for i, v in enumerate(levels)}
            X[c] = X[c].astype(str).map(maps[c]).astype("int32")
    num = X.select_dtypes(include=[np.number]).columns
    medians = X[num].median()
    X[num] = X[num].fillna(medians)
    return X, {"ind": ind, "maps": maps, "medians": medians, "cols": list(X.columns)}


def finite_prep_apply(X: pd.DataFrame, state):
    X = X.copy()
    for c in state["ind"]:
        X[f"{c}__isna"] = X[c].isna().astype("float32")
    for c, mp in state["maps"].items():
        if c in X.columns:
            X[c] = X[c].astype(str).map(mp).fillna(-1).astype("int32")
    num = state["medians"].index
    X[num] = X[num].fillna(state["medians"])
    return X.reindex(columns=state["cols"], fill_value=0.0)


class BaseModel:
    probabilistic = False

    def __init__(self, horizon: int, transform: str = "log1p", params: dict | None = None):
        self.horizon = horizon
        self.tf = TargetTransform(transform)
        self.params = dict(params or {})

    def fit(self, frame, features):
        raise NotImplementedError

    def predict(self, frame, features) -> np.ndarray:
        raise NotImplementedError

    def predict_quantiles(self, frame, features):
        raise NotImplementedError("point model, no quantiles")


class SeasonalMedian(BaseModel):
    def fit(self, frame, features):
        d = frame[["province", "week", "y", "year"]]
        yrs = np.sort(d["year"].unique())[-config.SEASONAL_MEDIAN_YEARS:]
        d = d[d["year"].isin(yrs)]
        self.cell = d.groupby(["province", "week"])["y"].median()
        self.prov = d.groupby("province")["y"].median()
        self.glob = float(d["y"].median())
        return self

    def predict(self, frame, features):
        key = pd.MultiIndex.from_arrays([frame["province"], frame["week"]])
        out = self.cell.reindex(key).to_numpy()
        pv = self.prov.reindex(frame["province"]).to_numpy()
        out = np.where(np.isnan(out), pv, out)
        out = np.where(np.isnan(out), self.glob, out)
        return np.clip(out, 0, PRED_CAP)


class RandomWalk(BaseModel):
    def fit(self, frame, features):
        return self

    def predict(self, frame, features):
        p = frame["y_lag_1"].to_numpy(dtype=float)
        return np.clip(np.nan_to_num(p, nan=0.0), 0, PRED_CAP)


class SeasonalNaive(BaseModel):
    def fit(self, frame, features):
        return self

    def predict(self, frame, features):
        p = frame["y_prioryear"].to_numpy(dtype=float)
        return np.clip(np.nan_to_num(p, nan=0.0), 0, PRED_CAP)


class LightGBMModel(BaseModel):
    def fit(self, frame, features):
        import lightgbm as lgb
        from lightgbm import log_evaluation
        cats = [c for c in CAT_NATIVE if c in features]
        X = as_category(Xof(frame, features), cats)
        y = frame["y"].to_numpy(float)
        p = {"n_estimators": 500, "n_jobs": 1, "verbosity": -1}
        p.update(self.params)
        if p.get("subsample", 1.0) < 1.0:
            p.setdefault("subsample_freq", 1)
        fit_kw = {}
        if self.tf.uses_offset:
            p.setdefault("objective", "poisson")
            fit_kw["init_score"] = self.tf.offset(frame["population"])
            ytr = y
        else:
            p.setdefault("objective", "regression")
            ytr = self.tf.forward(y)
        self.model = lgb.LGBMRegressor(**p)
        self.model.fit(X, ytr, categorical_feature=cats, callbacks=[log_evaluation(0)], **fit_kw)
        self.cats = cats
        return self

    def predict(self, frame, features):
        Xp = as_category(Xof(frame, features), self.cats)
        if self.tf.uses_offset:
            out = np.exp(self.model.predict(Xp, raw_score=True) + self.tf.offset(frame["population"]))
        else:
            out = np.expm1(self.model.predict(Xp))
        return np.clip(out, 0, PRED_CAP)


class XGBoostModel(BaseModel):
    def fit(self, frame, features):
        import xgboost as xgb
        cats = [c for c in CAT_NATIVE if c in features]
        X = as_category(Xof(frame, features), cats)
        self.n_rounds = int(self.params.get("n_estimators", 500))
        p = {"max_depth": 6, "eta": 0.05, "tree_method": "hist", "nthread": 1}
        p.update({k: v for k, v in self.params.items() if k != "n_estimators"})
        if self.tf.uses_offset:
            p["objective"] = "count:poisson"
            label, bm = frame["y"].to_numpy(float), self.tf.offset(frame["population"])
        else:
            p["objective"] = "reg:squarederror"
            label, bm = self.tf.forward(frame["y"]), None
        dtr = xgb.DMatrix(X, label=label, base_margin=bm, enable_categorical=True)
        self.booster = xgb.train(p, dtr, num_boost_round=self.n_rounds, verbose_eval=False)
        self.cats = cats
        return self

    def predict(self, frame, features):
        import xgboost as xgb
        Xp = as_category(Xof(frame, features), self.cats)
        bm = self.tf.offset(frame["population"]) if self.tf.uses_offset else None
        d = xgb.DMatrix(Xp, base_margin=bm, enable_categorical=True)
        raw = self.booster.predict(d)
        out = raw if self.tf.uses_offset else np.expm1(raw)
        return np.clip(out, 0, PRED_CAP)


class RandomForestModel(BaseModel):
    def __init__(self, horizon, transform="log1p", params=None):
        super().__init__(horizon, "log1p", params)
    probabilistic = True

    def fit(self, frame, features):
        from sklearn.ensemble import RandomForestRegressor
        cats = [c for c in CAT_NATIVE if c in features]
        X, self.prep_state = finite_prep_fit(Xof(frame, features), cats)
        p = {"n_estimators": 500, "n_jobs": -1, "random_state": config.SEED}
        p.update(self.params)
        self.model = RandomForestRegressor(**p)
        self.model.fit(X, self.tf.forward(frame["y"]))
        return self

    def predict(self, frame, features):
        X = finite_prep_apply(Xof(frame, features), self.prep_state)
        return np.clip(np.expm1(self.model.predict(X)), 0, PRED_CAP)

    def predict_quantiles(self, frame, features, quantiles=QUANTILE_LEVELS):
        X = finite_prep_apply(Xof(frame, features), self.prep_state)
        preds = np.stack([est.predict(X.to_numpy()) for est in self.model.estimators_], axis=1)
        qs = np.quantile(preds, quantiles, axis=1).T
        out = np.clip(np.expm1(qs), 0, PRED_CAP)
        return non_crossing(out)


class QuantileLGBM(BaseModel):
    probabilistic = True

    def fit(self, frame, features):
        import lightgbm as lgb
        from lightgbm import log_evaluation
        cats = [c for c in CAT_NATIVE if c in features]
        X = as_category(Xof(frame, features), cats)
        y = frame["y"].to_numpy(float)
        pop = frame["population"].to_numpy(float)
        self.on_rate_scale = self.tf.uses_offset
        ytr = np.log1p(y / pop * 1e5) if self.on_rate_scale else self.tf.forward(y)
        p = {"n_estimators": 500, "n_jobs": 1, "verbosity": -1, "objective": "quantile"}
        p.update({k: v for k, v in self.params.items() if k != "alpha"})
        if p.get("subsample", 1.0) < 1.0:
            p.setdefault("subsample_freq", 1)
        self.models, self.cats = {}, cats
        for a in QUANTILE_LEVELS:
            m = lgb.LGBMRegressor(alpha=a, **p)
            m.fit(X, ytr, categorical_feature=cats, callbacks=[log_evaluation(0)])
            self.models[a] = m
        return self

    def invert(self, raw, pop):
        if self.on_rate_scale:
            return np.expm1(raw) / 1e5 * pop
        return np.expm1(raw)

    def predict_quantiles(self, frame, features, quantiles=QUANTILE_LEVELS):
        Xp = as_category(Xof(frame, features), self.cats)
        pop = frame["population"].to_numpy(float)
        cols = [np.clip(self.invert(self.models[a].predict(Xp), pop), 0, PRED_CAP) for a in quantiles]
        return non_crossing(np.stack(cols, axis=1))

    def predict(self, frame, features):
        q = self.predict_quantiles(frame, features)
        return q[:, QUANTILE_LEVELS.index(0.50)]


class NBGLMModel(BaseModel):
    probabilistic = True

    AR_LOG = ("y_lag", "y_prioryear", "y_neighbor")

    def __init__(self, horizon, transform="raw_offset", params=None):
        super().__init__(horizon, "raw_offset", params)

    def design(self, frame, features, fit=False):
        import statsmodels.api as sm
        num = [f for f in features if f not in CAT_NATIVE]
        X = frame[num].copy()
        for c in [c for c in num if c.startswith(self.AR_LOG)]:
            X[c] = np.log1p(X[c].clip(lower=0))
        if fit:
            self.col_medians = X.median()
        X = X.fillna(self.col_medians)
        if fit:
            self.col_means = X.mean(); self.col_stds = X.std().replace(0, 1.0)
        X = (X - self.col_means) / self.col_stds
        cats = [c for c in CAT_NATIVE if c in features]
        C = frame[cats].copy()
        if "pandemic_phase" in C:
            C["pandemic_phase"] = pd.Categorical(C["pandemic_phase"].astype(str),
                                                 categories=config.PANDEMIC_LEVELS)
        dummies = pd.get_dummies(C, columns=cats, drop_first=True, dtype=float)
        D = pd.concat([X.reset_index(drop=True), dummies.reset_index(drop=True)], axis=1)
        if fit:
            self.design_cols = list(D.columns)
        D = D.reindex(columns=self.design_cols, fill_value=0.0)
        X = sm.add_constant(D, has_constant="add")
        dropped = getattr(self, "dropped_cols", ())
        return X.drop(columns=list(dropped)) if len(dropped) else X

    RANK_TOL = 1e-9

    def drop_aliased(self, X):
        from scipy.linalg import qr
        r = np.abs(np.diag(qr(np.asarray(X, float), mode="r")[0]))
        tol = r.max() * self.RANK_TOL
        self.dropped_cols = [c for c, ri in zip(X.columns, r) if ri <= tol]
        if self.dropped_cols:
            print(f"    NBGLMModel h={self.horizon}: {len(self.dropped_cols)} aliased column(s) not "
                  f"estimable on this block, dropped: {self.dropped_cols}", flush=True)
            X = X.drop(columns=self.dropped_cols)
        return X

    def fit(self, frame, features):
        import statsmodels.api as sm
        self.dropped_cols = []
        X = self.drop_aliased(self.design(frame, features, fit=True))
        y = frame["y"].to_numpy(float)
        off = self.tf.offset(frame["population"])
        pois = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit(maxiter=100)
        mu = np.clip(np.asarray(pois.predict(X, offset=off), float), 1e-6, None)
        aux_y = ((y - mu) ** 2 - y) / mu
        alpha = float(np.clip(sm.OLS(aux_y, mu).fit().params[0], 1e-3, 100.0))
        self.res = sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=alpha),
                          offset=off).fit(maxiter=100)
        self.alpha = alpha
        self.converged = bool(getattr(self.res, "converged", True))
        self.train_rows = int(len(y))
        self.train_max = float(np.nanmax(y)) if len(y) else float("nan")
        if not self.converged:
            print(f"    warning: NBGLMModel h={self.horizon}: IRLS did not converge on "
                  f"{self.train_rows} rows; predictions are not reproducible", flush=True)
        return self

    MAX_MULTIPLE = 10.0

    def predict(self, frame, features):
        off = self.tf.offset(frame["population"])
        mu = self.res.predict(self.design(frame, features), offset=off)
        mu = np.clip(np.asarray(mu, float), 0, PRED_CAP)
        cap = getattr(self, "train_max", float("nan")) * self.MAX_MULTIPLE
        if np.isfinite(cap) and cap > 0:
            n_extreme = int((mu > cap).sum())
            if n_extreme:
                print(f"    warning: NBGLMModel h={self.horizon}: {n_extreme} of {len(mu)} "
                      f"predictions exceed {cap:,.0f} ({self.MAX_MULTIPLE:g}x the fitted "
                      f"block's max of {self.train_max:,.0f}); max {mu.max():,.0f}", flush=True)
        return mu

    def predict_quantiles(self, frame, features, quantiles=QUANTILE_LEVELS):
        from scipy.stats import nbinom
        mu = self.predict(frame, features)
        r = 1.0 / self.alpha
        p = r / (r + np.maximum(mu, 1e-9))
        cols = [np.clip(nbinom.ppf(a, r, p), 0, PRED_CAP) for a in quantiles]
        return non_crossing(np.stack(cols, axis=1))


def non_crossing(q: np.ndarray) -> np.ndarray:
    return np.maximum.accumulate(np.asarray(q, float), axis=1)


def make_forward_chaining_folds(week_starts, n_folds=None, val_weeks=None, embargo=None):
    n_folds = config.INNER_FOLDS if n_folds is None else n_folds
    val_weeks = config.VAL_WEEKS if val_weeks is None else val_weeks
    embargo = config.EMBARGO_WEEKS if embargo is None else embargo
    ws = pd.to_datetime(pd.Series(week_starts).reset_index(drop=True))
    uniq = np.sort(ws.unique()); n = len(uniq)
    folds = []
    for i in range(n_folds):
        vs = n - (n_folds - i) * val_weeks
        ve = vs + val_weeks
        if vs - embargo <= 0:
            continue
        tr = ws.index[ws.isin(set(uniq[: vs - embargo]))].to_numpy()
        va = ws.index[ws.isin(set(uniq[vs:ve]))].to_numpy()
        folds.append((tr, va))
    return folds


def folds_for_horizon(week_starts, horizon):
    return make_forward_chaining_folds(week_starts, embargo=config.EMBARGO_WEEKS + horizon - 1)


def purge_for_holdout(train, holdout, horizon):
    cut = pd.to_datetime(pd.Series(holdout["week_start"])).min() - pd.Timedelta(weeks=horizon)
    return train[pd.to_datetime(train["week_start"]) < cut].reset_index(drop=True)


CANDIDATES = {
    "seasonal_median": dict(family="Baseline", builder=SeasonalMedian, tuned=False, offset=False, probabilistic=False),
    "random_walk":     dict(family="Baseline", builder=RandomWalk,     tuned=False, offset=False, probabilistic=False),
    "seasonal_naive":  dict(family="Baseline", builder=SeasonalNaive,  tuned=False, offset=False, probabilistic=False),
    "nb_glm":          dict(family="Baseline - statistical floor", builder=NBGLMModel, tuned=False, offset=False, probabilistic=True, fixed_transform="raw_offset"),
    "random_forest":   dict(family="Tree ensemble", builder=RandomForestModel, tuned=True, offset=False, probabilistic=True),
    "lightgbm":        dict(family="Tree ensemble", builder=LightGBMModel, tuned=True, offset=True,  probabilistic=False),
    "xgboost":         dict(family="Tree ensemble", builder=XGBoostModel,  tuned=True, offset=True,  probabilistic=False),
    "quantile_lgbm":   dict(family="Tree ensemble", builder=QuantileLGBM,  tuned=True, offset=True,  probabilistic=True),
}


PRED_COLUMNS = ["province", "province_code", "week_start", "year", "week", "horizon",
                "model", "family", "scope", "split", "fold", "seed", "target_transform",
                "y_true", "y_pred", "q05", "q25", "q50", "q75", "q95"]


def prediction_rows(frame, y_pred, quantiles, *, model, family, scope, split,
                    fold=-1, transform="log1p", horizon):
    yp = np.asarray(y_pred, float)
    if quantiles is None:
        q = np.repeat(yp[:, None], len(QUANTILE_LEVELS), axis=1)
    else:
        q = np.asarray(quantiles, float)
    return pd.DataFrame({
        "province": frame["province"].to_numpy(),
        "province_code": frame["province_code"].to_numpy() if "province_code" in frame else frame["province"].to_numpy(),
        "week_start": pd.to_datetime(frame["week_start"]).to_numpy(),
        "year": frame["year"].to_numpy(), "week": frame["week"].to_numpy(),
        "horizon": horizon, "model": model, "family": family, "scope": scope, "split": split,
        "fold": fold, "seed": -1, "target_transform": transform,
        "y_true": frame["y"].to_numpy(float), "y_pred": yp,
        "q05": q[:, 0], "q25": q[:, 1], "q50": q[:, 2], "q75": q[:, 3], "q95": q[:, 4]})


def write_predictions(df: pd.DataFrame, path):
    missing = [c for c in PRED_COLUMNS if c not in df.columns]
    assert not missing, f"prediction frame missing columns: {missing}"
    df[PRED_COLUMNS].to_parquet(path, index=False)


def mae(y, yhat):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(yhat, float))))


def pinball(y, q, alpha):
    y = np.asarray(y, float); q = np.asarray(q, float)
    d = y - q
    return float(np.mean(np.maximum(alpha * d, (alpha - 1.0) * d)))


def mean_pinball(y, quantiles):
    q = np.asarray(quantiles, float)
    return float(np.mean([pinball(y, q[:, i], a) for i, a in enumerate(QUANTILE_LEVELS)]))


def lgb_space(trial):
    return dict(
        n_estimators=trial.suggest_int("n_estimators", 100, 1000, log=True),
        num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
        max_depth=trial.suggest_int("max_depth", 3, 12),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
        subsample=trial.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
        min_child_samples=trial.suggest_int("min_child_samples", 5, 200, log=True),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        min_split_gain=trial.suggest_float("min_split_gain", 0.0, 0.5))


def xgb_space(trial):
    return dict(
        n_estimators=trial.suggest_int("n_estimators", 100, 1000, log=True),
        max_depth=trial.suggest_int("max_depth", 3, 12),
        eta=trial.suggest_float("eta", 0.01, 0.3, log=True),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
        min_child_weight=trial.suggest_float("min_child_weight", 1, 200, log=True),
        gamma=trial.suggest_float("gamma", 0.0, 5.0),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True))


def rf_space(trial):
    return dict(
        n_estimators=trial.suggest_int("n_estimators", 200, 600),
        max_depth=trial.suggest_categorical("max_depth", [None, 12, 20, 30]),
        max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5, 0.8]),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 50, log=True),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20))


SEARCH_SPACES = {"lightgbm": lgb_space, "xgboost": xgb_space,
                 "random_forest": rf_space, "quantile_lgbm": lgb_space}

TRIAL_BUDGET = {"lightgbm": 200, "xgboost": 200, "quantile_lgbm": 200, "random_forest": 40}


def score_config(name, params, transform, frame, features, folds, horizon=0):
    spec = CANDIDATES[name]
    probs = spec["probabilistic"]
    scores = []
    for tr, va in folds:
        Ftr, Fva = frame.iloc[tr], frame.iloc[va]
        m = spec["builder"](horizon, transform, params).fit(Ftr, features)
        yv = Fva["y"].to_numpy(float)
        scores.append(mean_pinball(yv, m.predict_quantiles(Fva, features)) if probs
                      else mae(yv, m.predict(Fva, features)))
    return float(np.mean(scores))


def design_key(features, horizon):
    import hashlib, json
    payload = json.dumps({
        "features": sorted(features), "horizon": horizon,
        "cv": [config.INNER_FOLDS, config.VAL_WEEKS, config.EMBARGO_WEEKS],
        "quantiles": config.QUANTILE_LEVELS, "holdout_frac": config.HOLDOUT_FRAC,
        "pandemic": [config.PANDEMIC_START, config.PANDEMIC_END, list(config.PANDEMIC_LEVELS)],
        "seasonal_years": config.SEASONAL_MEDIAN_YEARS,
    }, sort_keys=True)
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


def tune(name, horizon, frame, features, cache_dir, n_trials=None, patience=None, log=print):
    import json
    spec = CANDIDATES[name]
    key = design_key(features, horizon)
    cache = Path(cache_dir) / f"tune_{name}_h{horizon}.json"
    if cache.exists():
        try:
            cached = json.loads(cache.read_text())
            if cached.get("design_key") == key:
                return cached
            log(f"    tune cache for {name} h{horizon} stale (design changed), retuning")
        except Exception:
            pass
    if not spec["tuned"]:
        best = {"params": {}, "transform": spec.get("fixed_transform", "log1p"), "score": None,
                "design_key": key}
        cache.write_text(json.dumps(best)); return best

    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    folds = folds_for_horizon(frame["week_start"], horizon)
    space = SEARCH_SPACES[name]
    transforms = ["log1p", "raw_offset"] if spec["offset"] else ["log1p"]
    n_trials = TRIAL_BUDGET.get(name, config.OPTUNA_MAX_TRIALS) if n_trials is None else n_trials
    patience = config.OPTUNA_PATIENCE if patience is None else patience

    state = {"best": np.inf, "since": 0}

    def objective(trial):
        params = space(trial)
        tf = trial.suggest_categorical("target_transform", transforms)
        s = score_config(name, params, tf, frame, features, folds, horizon=horizon)
        if s < state["best"] - 1e-9:
            state["best"] = s; state["since"] = 0
        else:
            state["since"] += 1
        return s

    def early_stop(study, trial):
        if state["since"] >= patience:
            study.stop()

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=config.SEED))
    study.optimize(objective, n_trials=n_trials, callbacks=[early_stop],
                   gc_after_trial=True, show_progress_bar=False)
    bp = dict(study.best_params)
    tf = bp.pop("target_transform", "log1p")
    best = {"params": bp, "transform": tf, "score": float(study.best_value),
            "n_trials": len(study.trials), "design_key": key}
    cache.write_text(json.dumps(best))
    log(f"    tuned {name} h{horizon}: {len(study.trials)} trials, score {study.best_value:.3f}, tf={tf}")
    return best
