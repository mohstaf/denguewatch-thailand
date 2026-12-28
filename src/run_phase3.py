from __future__ import annotations

import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU",
               "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)

import sys
import time
import json
import subprocess
import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd

from src import config, data, features, models

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "models"
WORK = OUT / "phase3_work"
WORK.mkdir(parents=True, exist_ok=True)
PROGRESS = WORK / "progress.log"

ARMS = ["seasonal_median", "random_walk", "seasonal_naive", "nb_glm",
        "random_forest", "lightgbm", "xgboost", "quantile_lgbm", "lstm", "ann", "bayes"]

NN_ARMS = ["lstm", "ann"]
NN_HYPER = dict(seq_len=52, hidden=64, layers=1, dropout=0.2, lr=1e-3, weight_decay=1e-5,
                batch_size=256, max_epochs=60, patience=8, seed=config.SEED)


def prep_nn_panel(horizon):
    panel = data.load_panel()
    fs = features.build_features(panel, horizon=horizon)
    frame = fs.frame.copy()
    raw = panel[["province", "week_start", "temp_mean", "rh_mean", "total_precip_mm"]]
    frame = frame.merge(raw, on=["province", "week_start"], how="left")
    provs = sorted(frame["province"].unique())
    frame["province_code_idx"] = frame["province"].map({p: i for i, p in enumerate(provs)})
    PAND_REF = "Pandemic"
    pand_cat = pd.Categorical(frame["pandemic_phase"].astype(str), categories=config.PANDEMIC_LEVELS)
    pand = pd.get_dummies(pand_cat, prefix="pand", dtype=float).drop(columns=[f"pand_{PAND_REF}"])
    frame = pd.concat([frame.reset_index(drop=True), pand.reset_index(drop=True)], axis=1)
    frame["is_train"] = data.temporal_train_mask(panel).to_numpy()

    numeric = [f for f in fs.features if f not in config.CATEGORICAL]
    feature_cols = numeric + list(pand.columns)
    static_cols = ["pop_density", "sin1", "cos1", "sin2", "cos2"] + list(pand.columns)

    train = frame[frame["is_train"]].reset_index(drop=True)
    folds_ws = []
    for tri, vai in models.folds_for_horizon(train["week_start"], horizon):
        folds_ws.append({"train_ws": sorted(set(train.iloc[tri]["week_start"].astype(str))),
                         "val_ws": sorted(set(train.iloc[vai]["week_start"].astype(str)))})
    holdout_ws = sorted(set(frame.loc[~frame["is_train"], "week_start"].astype(str)))
    cut = pd.to_datetime(pd.Series(holdout_ws)).min() - pd.Timedelta(weeks=horizon)
    train_ws_all = sorted(w for w in set(train["week_start"].astype(str)) if pd.Timestamp(w) < cut)
    keep = (["province", "week_start", "year", "week", "province_code_idx", "population", "y"]
            + SEQ_EXTRA + feature_cols + [c for c in static_cols if c not in feature_cols])
    keep = list(dict.fromkeys([c for c in keep if c in frame.columns]))
    return frame[keep], feature_cols, static_cols, folds_ws, train_ws_all, holdout_ws


SEQ_EXTRA = ["temp_mean", "rh_mean", "total_precip_mm"]


def run_nn_arm(name, horizon, log=None):
    nn_panel, feat_cols, static_cols, folds_ws, train_ws_all, holdout_ws = prep_nn_panel(horizon)
    panel_path = WORK / f"nn_panel_{name}_h{horizon}.parquet"
    nn_panel.to_parquet(panel_path, index=False)
    job = dict(arch=name, horizon=horizon, panel_parquet=str(panel_path),
               feature_cols=feat_cols, static_cols=static_cols, folds=folds_ws,
               train_ws_all=train_ws_all, holdout_ws=holdout_ws,
               pred_cap=float(config.PRED_CAP), val_weeks=int(config.VAL_WEEKS),
               embargo=int(config.EMBARGO_WEEKS + horizon - 1),
               out_parquet=str(WORK / f"nn_out_{name}_h{horizon}.parquet"), **NN_HYPER)
    job_path = WORK / f"nn_job_{name}_h{horizon}.json"
    job_path.write_text(json.dumps(job))
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_THREADING_LAYER="GNU", KMP_DUPLICATE_LIB_OK="TRUE")
    logf = WORK / f"nn_{name}_h{horizon}.log"
    with open(logf, "w") as lf:
        subprocess.run([sys.executable, "-m", "src.nn_trainer", "--config", str(job_path)],
                       env=env, check=True, stdout=lf, stderr=subprocess.STDOUT, cwd=str(ROOT))
    pred = pd.read_parquet(job["out_parquet"])
    code = data.load_panel().groupby("province")["province_code"].first()
    pred["province_code"] = pred["province"].map(code)
    panel_path.unlink(missing_ok=True)
    return pred


BAYES_R = ROOT / "src" / "bayes_inla.R"
BAYES_TIMEOUT = 600
BAYES_AR = ("y_lag", "y_prioryear", "y_neighbor")


def bayes_design(train, pred, features):
    num = [f for f in features if f not in config.CATEGORICAL]

    def logify(fr):
        X = fr[num].copy()
        for c in [c for c in num if c.startswith(BAYES_AR)]:
            X[c] = np.log1p(X[c].clip(lower=0))
        return X

    Xtr, Xpr = logify(train), logify(pred)
    med = Xtr.median()
    Xtr, Xpr = Xtr.fillna(med), Xpr.fillna(med)
    mean, std = Xtr.mean(), Xtr.std().replace(0, 1.0)
    Xtr, Xpr = (Xtr - mean) / std, (Xpr - mean) / std

    provs = sorted(set(train["province"]) | set(pred["province"]))
    pmap = {p: i + 1 for i, p in enumerate(provs)}

    def pand(fr):
        cat = pd.Categorical(fr["pandemic_phase"].astype(str), categories=config.PANDEMIC_LEVELS)
        return pd.get_dummies(cat, prefix="pand", drop_first=True, dtype=float)
    Ptr, Ppr = pand(train), pand(pred)
    pcols = sorted(set(Ptr.columns) | set(Ppr.columns))
    Ptr, Ppr = Ptr.reindex(columns=pcols, fill_value=0.0), Ppr.reindex(columns=pcols, fill_value=0.0)

    def block(fr, X, P, is_pred):
        d = pd.concat([X.reset_index(drop=True), P.reset_index(drop=True)], axis=1)
        d.insert(0, "is_pred", int(is_pred))
        d.insert(0, "province_idx", fr["province"].map(pmap).to_numpy())
        d.insert(0, "E_pop", fr["population"].to_numpy(float) / 1e5)
        d.insert(0, "y", fr["y"].to_numpy(float) if not is_pred else np.nan)
        d.insert(0, "row_id", np.arange(len(fr)) + (10_000_000 if is_pred else 0))
        return d

    tr = block(train, Xtr, Ptr, False)
    pr = block(pred, Xpr, Ppr, True)
    d = pd.concat([tr, pr], ignore_index=True)
    import re
    reserved = {"row_id", "y", "E_pop", "province_idx", "is_pred"}
    d.columns = [c if c in reserved else re.sub(r"[^0-9A-Za-z_]", "_", c) for c in d.columns]
    return d


def bayes_fit_predict(train, pred, features, tag):
    d = bayes_design(train, pred, features)
    tag = f"{tag}_p{os.getpid()}"
    fin = WORK / f"bayes_in_{tag}.csv"
    fout = WORK / f"bayes_out_{tag}.csv"
    d.to_csv(fin, index=False)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_THREADING_LAYER="GNU", KMP_DUPLICATE_LIB_OK="TRUE")
    logf = WORK / f"bayes_{tag}.log"
    with open(logf, "w") as lf:
        subprocess.run(["Rscript", str(BAYES_R), str(fin), str(fout)], env=env, check=True,
                       timeout=BAYES_TIMEOUT, stdout=lf, stderr=subprocess.STDOUT, cwd=str(ROOT))
    out = pd.read_csv(fout).set_index("row_id")
    ids = np.arange(len(pred)) + 10_000_000
    q = out.loc[ids, ["q05", "q25", "q50", "q75", "q95"]].to_numpy(float)
    q = models.non_crossing(np.clip(q, 0, config.PRED_CAP))
    fin.unlink(missing_ok=True); fout.unlink(missing_ok=True)
    return q


def run_bayes_arm(horizon, train, holdout, features, log=None):
    rows = []
    for i, (tri, vai) in enumerate(models.folds_for_horizon(train["week_start"], horizon)):
        Ftr, Fva = train.iloc[tri], train.iloc[vai]
        q = bayes_fit_predict(Ftr, Fva, features, f"h{horizon}_f{i}")
        rows.append(models.prediction_rows(Fva, q[:, 2], q, model="bayes", family="Baseline - Bayesian",
                                           scope="all_province", split="oof", fold=i,
                                           transform="raw_offset", horizon=horizon))
    train_ho = models.purge_for_holdout(train, holdout, horizon)
    q = bayes_fit_predict(train_ho, holdout, features, f"h{horizon}_hold")
    rows.append(models.prediction_rows(holdout, q[:, 2], q, model="bayes", family="Baseline - Bayesian",
                                       scope="all_province", split="holdout", fold=-1,
                                       transform="raw_offset", horizon=horizon))
    return pd.concat(rows, ignore_index=True)


def log(msg: str):
    line = f"{dt.datetime.now().isoformat(timespec='seconds')}  {msg}"
    print(line, flush=True)
    with open(PROGRESS, "a") as f:
        f.write(line + "\n")


def check_leakage(log=log):
    panel = data.load_panel()
    results = {}
    for h in (1, 7, 13):
        db = features.date_boundary_test(panel, cutoff="2023-06-30", horizon=h,
                                         y_lag_candidates=True, neighbour=True)
        st = features.date_boundary_selftest(panel, cutoff="2023-06-30", horizon=h)
        ob = features.origin_boundary_test(panel, as_of="2023-06-30", horizon=h,
                                           y_lag_candidates=True, neighbour=True)
        results[f"boundary_h{h}"] = db["passed"]
        results[f"origin_h{h}"] = ob["passed"]
        results[f"selftest_h{h}"] = st["leak_detected"]
        assert db["passed"], f"date_boundary_test failed at h{h}: {db}"
        assert ob["passed"], f"origin_boundary_test failed at h{h}: {ob}"
        assert st["leak_detected"], f"date_boundary_selftest failed at h{h}: {st}"
        log(f"    leakage check h{h}: boundary passed ({db['n_rows_checked']} rows), "
            f"origin passed ({ob['n_rows_checked']} rows), self-test detects a planted leak")
    fs = features.build_features(panel, horizon=13, y_lag_candidates=True, neighbour=True)
    sh = features.feature_shuffle_test(fs)
    results["shuffle_r2"] = sh["mean_r2_on_shuffled_target"]
    assert sh["passed"], f"feature_shuffle_test failed (learned signal on a shuffled target): {sh}"
    log(f"    leakage check: shuffled-target R^2 = {sh['mean_r2_on_shuffled_target']:.4f}, close to 0 as expected")
    (WORK / "leakage_checks.json").write_text(json.dumps(results, indent=2, default=float))
    log("    all leakage checks pass")
    return results


def prepare(horizon: int):
    panel = data.load_panel()
    fs = features.build_features(panel, horizon=horizon)
    frame = fs.frame.copy()
    frame["is_train"] = data.temporal_train_mask(panel).to_numpy()
    frame = frame.dropna(subset=["y_lag_1"]).reset_index(drop=True)
    pop = frame["population"].to_numpy(float)
    assert np.isfinite(pop).all() and (pop > 0).all(), "population offset must be finite and > 0"
    assert not frame["y"].isna().any() and (frame["y"].to_numpy() >= 0).all(), "y must be finite and >= 0"
    train = frame[frame["is_train"]].reset_index(drop=True)
    holdout = frame[~frame["is_train"]].reset_index(drop=True)
    return train, holdout, fs.features


def require_convergence(m, name, horizon, what):
    if getattr(m, "converged", True) is False:
        raise RuntimeError(f"{name} h={horizon} {what}: the fit did not converge, so no "
                           f"predictions are written")


def run_arm(name, horizon, train, holdout, features, log=log):
    spec = models.CANDIDATES[name]
    fam, probs = spec["family"], spec["probabilistic"]
    tuned = models.tune(name, horizon, train, features, WORK, log=log)
    params, tf = tuned["params"], tuned["transform"]
    rows = []

    folds = models.folds_for_horizon(train["week_start"], horizon)
    for i, (tri, vai) in enumerate(folds):
        Ftr, Fva = train.iloc[tri], train.iloc[vai]
        m = spec["builder"](horizon, tf, params).fit(Ftr, features)
        require_convergence(m, name, horizon, f"fold {i}")
        q = m.predict_quantiles(Fva, features) if probs else None
        yp = m.predict(Fva, features) if not probs else q[:, models.QUANTILE_LEVELS.index(0.50)]
        rows.append(models.prediction_rows(Fva, yp, q, model=name, family=fam, scope="all_province",
                                           split="oof", fold=i, transform=tf, horizon=horizon))

    train_ho = models.purge_for_holdout(train, holdout, horizon)
    m = spec["builder"](horizon, tf, params).fit(train_ho, features)
    require_convergence(m, name, horizon, "test-period")
    q = m.predict_quantiles(holdout, features) if probs else None
    yp = m.predict(holdout, features) if not probs else q[:, models.QUANTILE_LEVELS.index(0.50)]
    rows.append(models.prediction_rows(holdout, yp, q, model=name, family=fam, scope="all_province",
                                       split="holdout", fold=-1, transform=tf, horizon=horizon))
    return pd.concat(rows, ignore_index=True)


def run_horizon(horizon, arms, log=log):
    log(f"[h{horizon}] preparing design matrix ...")
    train, holdout, feats = prepare(horizon)
    log(f"[h{horizon}] train {len(train)} rows / test {len(holdout)} rows / {len(feats)} features")
    for a in arms:
        done = WORK / f"arm_{a}_h{horizon}.done"
        if done.exists():
            log(f"[h{horizon}] {a}: already done, skipping (resume)")
            continue
        t0 = time.time()
        log(f"[h{horizon}] {a}: running ...")
        try:
            if a in NN_ARMS:
                pred = run_nn_arm(a, horizon, log=log)
            elif a == "bayes":
                pred = run_bayes_arm(horizon, train, holdout, feats, log=log)
            else:
                pred = run_arm(a, horizon, train, holdout, feats, log=log)
            models.write_predictions(pred, WORK / f"arm_{a}_h{horizon}.parquet")
            done.write_text(dt.datetime.now().isoformat(timespec="seconds"))
            log(f"[h{horizon}] {a}: done ({time.time()-t0:.0f}s, {len(pred)} rows)")
        except Exception as e:
            import traceback
            log(f"[h{horizon}] {a}: failed, will run again on resume: {e}")
            (WORK / f"arm_{a}_h{horizon}.error.log").write_text(traceback.format_exc())

    parts = [pd.read_parquet(WORK / f"arm_{a}_h{horizon}.parquet")
             for a in arms if (WORK / f"arm_{a}_h{horizon}.done").exists()]
    if parts:
        allrows = pd.concat(parts, ignore_index=True)
        dest = OUT / f"predictions_h{horizon}.parquet"
        if dest.exists():
            have = set(pd.read_parquet(dest, columns=["model"])["model"].unique())
            new = set(allrows["model"].unique())
            if not have.issubset(new):
                part = OUT / f"predictions_h{horizon}.partial.parquet"
                models.write_predictions(allrows, part)
                log(f"[h{horizon}] did not overwrite {dest.name}: it holds {len(have)} models "
                    f"and this run produced {len(new)} (missing {sorted(have - new)}). "
                    f"Wrote {part.name} instead; merge the two or delete the first.")
                return
        models.write_predictions(allrows, dest)
        n_done = sum((WORK / f"arm_{a}_h{horizon}.done").exists() for a in arms)
        log(f"[h{horizon}] wrote predictions_h{horizon}.parquet ({n_done}/{len(arms)} models, {len(allrows)} rows)")


def main(horizons=None, arms=None):
    horizons = config.HORIZONS if horizons is None else horizons
    arms = ARMS if arms is None else arms
    total = len(horizons) * len(arms)
    log(f"model comparison started: {len(arms)} models x {len(horizons)} horizons = {total} fits")
    log(f"    models: {arms}")
    log("leakage checks before fitting")
    check_leakage(log=log)
    t0 = time.time()
    for h in horizons:
        run_horizon(h, arms, log=log)
        n_done = sum((WORK / f"arm_{a}_h{hh}.done").exists() for hh in horizons for a in arms)
        log(f"progress: {n_done}/{total} (model, horizon) fits done, {time.time()-t0:.0f}s elapsed")
    log(f"model comparison finished in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    hs = None
    if len(sys.argv) > 1:
        hs = [int(x) for x in sys.argv[1:]]
    main(horizons=hs)
