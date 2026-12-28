import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import json
import numpy as np
import pandas as pd
from src import data, features, models, config

WORK = config.MODELS_DIR / "phase3_work"
DM = "random_forest"
assert config.DEPLOYED_MODEL == DM, f"run_forecast is {DM}-specific; config.DEPLOYED_MODEL={config.DEPLOYED_MODEL}"
QL = ["q05", "q25", "q50", "q75", "q95"]
STATIC = ["province", "p_code", "province_code", "population", "area_km2", "pop_density"]
OBSERVED = ["df", "dhf", "dss", "cf", "hfmd", "temp_mean", "rh_mean", "total_precip_mm", "y", "incidence"]


def extend_panel(p, n_weeks):
    last = pd.to_datetime(p["week_start"]).max()
    grid = data.next_epiweeks(last, n_weeks)
    cal = []
    for target_start, last_day in grid:
        yr = int(target_start.year)
        wks = data.thai_epiweeks(yr)
        wk = [i for i, (a, b) in enumerate(wks, start=1) if a == target_start][0]
        cal.append((yr, wk, len(wks)))
    rows = []
    for prov, g in p.groupby("province"):
        base = g.sort_values("week_start").iloc[-1]
        for k in range(1, n_weeks + 1):
            ws, we = grid[k - 1]
            yr, wk, wiy = cal[k - 1]
            r = {c: base[c] for c in STATIC}
            r["week_start"] = ws
            r["week_end"] = we
            r["year"] = yr
            r["month"] = int(ws.month)
            r["week"] = wk
            r["weeks_in_year"] = wiy
            r["woy_frac"] = wk / wiy
            for c in OBSERVED:
                r[c] = np.nan
            rows.append(r)
    ext = pd.concat([p, pd.DataFrame(rows)], ignore_index=True)
    return ext.sort_values(["province", "week_start"]).reset_index(drop=True), last


def main():
    data.epiweek_selftest()
    p = data.load_panel()
    if "week_end" in p.columns:
        span = (pd.to_datetime(p["week_end"]) - pd.to_datetime(p["week_start"])).dt.days + 1
        complete = p.loc[span >= 7, "week_start"]
        if len(complete):
            p = p[pd.to_datetime(p["week_start"]) <= complete.max()].reset_index(drop=True)
    maxh = max(config.DEPLOYED_HORIZONS)
    ext, last = extend_panel(p, maxh)
    week_grid = dict(enumerate(data.next_epiweeks(last, max(config.DEPLOYED_HORIZONS)), start=1))
    for step in config.DEPLOYED_HORIZONS:
        first_day, last_day = week_grid[step]
        n_days = (last_day - first_day).days + 1
        if n_days < 7:
            print(f"  h{step} target {first_day.date()} covers {n_days} days, not a full seven. Its "
                  "count is not comparable with the weeks either side.", flush=True)
    print(f"forecasting from the last complete observed week {last.date()}, horizons {config.DEPLOYED_HORIZONS}", flush=True)

    out = []
    for h in config.DEPLOYED_HORIZONS:
        fs = features.build_features(ext, horizon=h)
        frame = fs.frame
        tuned = json.loads((WORK / f"tune_{DM}_h{h}.json").read_text())
        design_key = models.design_key(fs.features, h)
        assert tuned.get("design_key") == design_key, (
            f"stale tune cache for h{h}: the design changed since tuning, retune required "
            f"(stored {tuned.get('design_key')} != current {design_key})")
        params = tuned["params"]
        target = week_grid[h][0]
        fwd = frame[pd.to_datetime(frame["week_start"]) == target]
        trainable = frame[frame["y"].notna() & (pd.to_datetime(frame["week_start"]) <= last)]
        m = models.RandomForestModel(h, "log1p", params).fit(trainable, fs.features)
        q = m.predict_quantiles(fwd, fs.features)
        assert q.shape[1] == len(QL), f"quantile count {q.shape[1]} != {len(QL)} column names"
        for i, (_, r) in enumerate(fwd.iterrows()):
            out.append({"province": r["province"], "horizon": h, "target_week": target,
                        **{c: float(q[i, j]) for j, c in enumerate(QL)}})
        print(f"  h{h}: refit on {len(trainable)} rows, forecast {len(fwd)} provinces for {target.date()} "
              f"(median {np.median(q[:, 2]):.0f} cases)", flush=True)

    live = pd.DataFrame(out)
    config.DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
    live[["province", "horizon", "target_week"] + QL].to_parquet(config.DEPLOY_DIR / "live_forecasts.parquet", index=False)
    meta_fp = config.DEPLOY_DIR / "meta.json"
    meta = json.loads(meta_fp.read_text()) if meta_fp.exists() else {}
    meta["mode"] = "forward-forecast"
    meta["as_of"] = last.date().isoformat()
    meta["forecast_horizons"] = list(config.DEPLOYED_HORIZONS)
    meta_fp.write_text(json.dumps(meta, indent=2))
    print(f"wrote {len(live)} forward forecasts to models/deployment/live_forecasts.parquet; "
          f"meta.as_of = {last.date()}")


if __name__ == "__main__":
    main()
