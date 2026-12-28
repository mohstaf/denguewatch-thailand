import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import json
import time
import numpy as np
import pandas as pd
from src import data, models, config, run_phase3, metrics


WORK = config.MODELS_DIR / "phase3_work"
DM = config.DEPLOYED_MODEL
QCOLS = ["q05", "q25", "q50", "q75", "q95"]

def health_regions():
    m = data.province_regions()
    assert m.groupby("province").h_region.nunique().max() == 1, "a province maps to >1 health region"
    return {r.province: int(r.h_region) for r in m.itertuples()}


PROV2REG = health_regions()
REGIONS = {}
for prov_name, region_id in PROV2REG.items():
    REGIONS.setdefault(f"R{region_id:02d}", []).append(prov_name)
REGIONS = {k: sorted(v) for k, v in sorted(REGIONS.items())}


def macro_scores(df):
    d = df.dropna(subset=["y_pred"]).copy()
    d["ae"] = (d.y_true - d.y_pred).abs()
    d["wis"] = metrics.wis(d.y_true.to_numpy(float), d[QCOLS].to_numpy(float))
    g = d.groupby("province")[["ae", "wis"]].mean()
    return float(g.ae.mean()), float(g.wis.mean()), int(len(g))


def main():
    t0 = time.time()
    rows = []
    for h in config.HORIZONS:
        train, holdout, feats = run_phase3.prepare(h)
        miss = set(holdout.province.unique()) - set(PROV2REG)
        assert not miss, f"provinces missing from the region map: {sorted(miss)}"
        train_ho = models.purge_for_holdout(train, holdout, h)
        params = json.loads((WORK / f"tune_{DM}_h{h}.json").read_text())["params"]

        out = []
        for reg, provs in REGIONS.items():
            gtr = train_ho[train_ho.province.isin(provs)]
            gho = holdout[holdout.province.isin(provs)]
            if not len(gtr) or not len(gho):
                continue
            m = models.RandomForestModel(h, "log1p", params).fit(gtr, feats)
            q = m.predict_quantiles(gho, feats)
            o = gho[["province", "province_code", "week_start", "year", "week"]].copy()
            o["horizon"] = h; o["model"] = DM; o["family"] = "ML"; o["scope"] = "region"
            o["region"] = reg; o["split"] = "holdout"; o["fold"] = np.nan; o["seed"] = -1
            o["target_transform"] = "log1p"; o["y_true"] = gho["y"].to_numpy(float)
            o["y_pred"] = q[:, 2]
            for i, c in enumerate(QCOLS):
                o[c] = q[:, i]
            out.append(o)
        reg_df = pd.concat(out, ignore_index=True)
        reg_df.to_parquet(config.MODELS_DIR / f"scope_region_h{h}.parquet", index=False)

        r_mae, r_wis, r_n = macro_scores(reg_df)
        row = {"horizon": h, "region_mae": r_mae, "region_wis": r_wis, "n_prov": r_n}

        pp = config.MODELS_DIR / f"scope_perprov_h{h}.parquet"
        if pp.exists():
            p_mae, p_wis, _ = macro_scores(pd.read_parquet(pp))
            row.update(perprov_mae=p_mae, perprov_wis=p_wis)
        ap = config.MODELS_DIR / f"scope_allprov_h{h}.parquet"
        if ap.exists():
            a = pd.read_parquet(ap)
        else:
            fr = config.MODELS_DIR / f"predictions_h{h}.parquet"
            a = metrics.select_rows(pd.read_parquet(fr), split="holdout", scope="all_province", model=DM) if fr.exists() else None
        if a is not None and len(a):
            a_mae, a_wis, _ = macro_scores(a)
            row.update(allprov_mae=a_mae, allprov_wis=a_wis)
        rows.append(row)
        print(f"  h{h}: region fits done ({(time.time()-t0)/60:.1f} min)  "
              f"region WIS {r_wis:.3f} vs all {row.get('allprov_wis', float('nan')):.3f}", flush=True)

    df = pd.DataFrame(rows)
    df["region_beats_all_wis"] = df.region_wis < df.get("allprov_wis", np.inf)
    df.to_csv(config.MODELS_DIR / "scope_region_summary.csv", index=False)
    print("\nRegional, all-province and per-province (test period, macro over provinces)")
    print(df.to_string(index=False))
    if "allprov_wis" in df:
        print(f"\nregion beats all-province on WIS at {int(df.region_beats_all_wis.sum())}/{len(df)} horizons")
        print(f"mean WIS  region {df.region_wis.mean():.3f} | all-province {df.allprov_wis.mean():.3f}"
              + (f" | per-province {df.perprov_wis.mean():.3f}" if "perprov_wis" in df else ""))
    print(f"\ndone in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
