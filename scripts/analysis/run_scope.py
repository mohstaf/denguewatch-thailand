import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import json
import time
import pandas as pd
from src import models, config, run_phase3

WORK = config.MODELS_DIR / "phase3_work"
DM = "random_forest"
FAM = "Tree ensemble"
Q50 = models.QUANTILE_LEVELS.index(0.50)
COLDSTART_HORIZONS = [1]


def load_params(h):
    return json.loads((WORK / f"tune_{DM}_h{h}.json").read_text())["params"]


def fit_predict(train_rows, score_rows, feats, h, params):
    m = models.RandomForestModel(h, "log1p", params).fit(train_rows, feats)
    q = m.predict_quantiles(score_rows, feats)
    return q, q[:, Q50]


def per_province():
    for h in config.HORIZONS:
        out = config.MODELS_DIR / f"scope_perprov_h{h}.parquet"
        if out.exists():
            print(f"[perprov h{h}] exists, skip", flush=True)
            continue
        t0 = time.time()
        train, holdout, feats = run_phase3.prepare(h)
        params = load_params(h)
        rows, nprov = [], 0
        for prov, gtr in train.groupby("province"):
            gho = holdout[holdout.province == prov]
            if len(gho) == 0:
                continue
            gtr_p = models.purge_for_holdout(gtr, holdout, h)
            q, yp = fit_predict(gtr_p, gho, feats, h, params)
            rows.append(models.prediction_rows(gho, yp, q, model=DM, family=FAM, scope="per_province",
                                               split="holdout", fold=-1, transform="log1p", horizon=h))
            nprov += 1
        pd.concat(rows, ignore_index=True).to_parquet(out, index=False)
        print(f"[perprov h{h}] wrote {out.name}: {nprov} provinces, {(time.time()-t0)/60:.1f} min", flush=True)


def all_province():
    for h in COLDSTART_HORIZONS:
        out = config.MODELS_DIR / f"scope_allprov_h{h}.parquet"
        if out.exists():
            print(f"[allprov h{h}] exists, skip", flush=True)
            continue
        t0 = time.time()
        train, holdout, feats = run_phase3.prepare(h)
        params = load_params(h)
        tr = models.purge_for_holdout(train, holdout, h)
        q, yp = fit_predict(tr, holdout, feats, h, params)
        rows = models.prediction_rows(holdout, yp, q, model=DM, family=FAM, scope="all_province",
                                      split="holdout", fold=-1, transform="log1p", horizon=h)
        rows.to_parquet(out, index=False)
        print(f"[allprov h{h}] wrote {out.name}: {len(rows)} rows, {(time.time()-t0)/60:.1f} min", flush=True)


def cold_start():
    for h in COLDSTART_HORIZONS:
        out = config.MODELS_DIR / f"scope_coldstart_h{h}.parquet"
        if out.exists():
            print(f"[cold h{h}] exists, skip", flush=True)
            continue
        t0 = time.time()
        train, holdout, feats = run_phase3.prepare(h)
        params = load_params(h)
        provinces = sorted(holdout.province.unique())
        rows = []
        for i, prov in enumerate(provinces):
            gho = holdout[holdout.province == prov]
            if len(gho) == 0:
                continue
            tr_excl = models.purge_for_holdout(train[train.province != prov], holdout, h)
            q, yp = fit_predict(tr_excl, gho, feats, h, params)
            rows.append(models.prediction_rows(gho, yp, q, model=DM, family=FAM, scope="cold_start",
                                               split="holdout", fold=-1, transform="log1p", horizon=h))
            if (i + 1) % 15 == 0:
                print(f"[cold h{h}] {i+1}/{len(provinces)} provinces ({(time.time()-t0)/60:.1f} min)", flush=True)
        pd.concat(rows, ignore_index=True).to_parquet(out, index=False)
        print(f"[cold h{h}] wrote {out.name}: {len(rows)} provinces, {(time.time()-t0)/60:.1f} min", flush=True)


def main():
    t0 = time.time()
    print(f"deployed model = {DM}; per-province + leave-one-province-out cold-start refits")
    print("per-province refits (all 13 horizons) ...", flush=True)
    per_province()
    print("all-province refit (h=1; the reference for the province-excluded refits) ...", flush=True)
    all_province()
    print("leave-one-province-out cold-start refits (h=1; full-data fits) ...", flush=True)
    cold_start()
    print(f"done in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
