import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import numpy as np
import pandas as pd
from src import data, config, metrics
from src.alerts import p_exceed

HZ = [1, 4, 13]
DM = "random_forest"
N_BOOT = 1000
SMALL_COUNT = 5
THRESHOLD_SWEEP = (0.80, 0.85, 0.90, 0.95)


def holdout(h):
    d = pd.read_parquet(config.MODELS_DIR / f"predictions_h{h}.parquet")
    return d[(d.model == DM) & (d.split == "holdout") & (d.seed.fillna(-1) == -1)].copy()


def main():
    panel = data.load_panel()
    tr = panel[data.temporal_train_mask(panel).to_numpy()]
    thr = metrics.outbreak_threshold(tr[["province", "y"]])
    pop = panel.sort_values("week_start").groupby("province")["population"].last()
    rng = np.random.RandomState(0)

    per_rows, ci_rows = [], []
    for h in HZ:
        d = holdout(h)
        om = metrics.outbreak_metrics(d, thr)
        om["horizon"] = h
        om["threshold_count"] = om["province"].map(thr)
        om["threshold_per100k"] = om["province"].map(lambda p: thr.get(p, np.nan) / pop.get(p, np.nan) * 1e5)
        per_rows.append(om)

        provs = om["province"].to_numpy()
        outbreak_weeks_total = int(om["n_outbreak_weeks"].sum())
        for metric in ["sensitivity", "specificity", "precision", "median_lead_wk"]:
            vals = om.set_index("province")[metric]
            point = float(np.nanmean(vals.to_numpy()))
            boot = []
            for _ in range(N_BOOT):
                samp = rng.choice(provs, size=len(provs), replace=True)
                boot.append(np.nanmean(vals.reindex(samp).to_numpy()))
            lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            ci_rows.append({"horizon": h, "metric": metric, "macro_mean": point,
                            "ci_lo": float(lo), "ci_hi": float(hi), "n_outbreak_weeks": outbreak_weeks_total})
        small = om["threshold_count"] <= SMALL_COUNT
        print(f"  h{h:2d}: sens {ci_rows[-4]['macro_mean']:.2f} [{ci_rows[-4]['ci_lo']:.2f},{ci_rows[-4]['ci_hi']:.2f}]  "
              f"lead {ci_rows[-1]['macro_mean']:.2f} wk [{ci_rows[-1]['ci_lo']:.2f},{ci_rows[-1]['ci_hi']:.2f}]  "
              f"| {int(small.sum())}/77 provinces have a small-integer threshold (<= {SMALL_COUNT})", flush=True)

    pd.concat(per_rows, ignore_index=True).to_csv(config.MODELS_DIR / "outbreak_perprovince.csv", index=False)
    pd.DataFrame(ci_rows).to_csv(config.MODELS_DIR / "outbreak_ci.csv", index=False)

    sweep = []
    d1 = holdout(1)
    for q in THRESHOLD_SWEEP:
        t_q = metrics.outbreak_threshold(tr[["province", "y"]], q=q)
        m_q = metrics.outbreak_metrics(d1, t_q)
        prec = float(m_q.precision.mean())
        contrib = set(m_q.loc[m_q.precision.notna(), "province"])
        contributing = d1[d1.province.isin(contrib)]
        base = float((contributing.y_true.to_numpy() > contributing.province.map(t_q).to_numpy()).mean())
        base_all = float((d1.y_true.to_numpy() > d1.province.map(t_q).to_numpy()).mean())
        limits = d1.province.map(t_q).to_numpy()
        p_above = np.array([p_exceed(r, tt) for (_, r), tt in zip(d1.iterrows(), limits)])
        above = (d1.q50.to_numpy() >= limits) | (p_above >= 0.5)
        watch = float((((d1.q95.to_numpy() >= limits) | (p_above >= 0.2)) & ~above).mean())
        sweep.append({"percentile": int(q * 100), "horizon": 1,
                      "base_rate": base, "base_rate_all_77": base_all,
                      "n_provinces_contributing": len(contrib),
                      "watch_tier_share": watch,
                      "sensitivity": float(m_q.sensitivity.mean()),
                      "specificity": float(m_q.specificity.mean()),
                      "precision": prec,
                      "precision_lift_over_base": prec / base if base else float("nan"),
                      "median_lead_wk": float(m_q.median_lead_wk.mean())})
    pd.DataFrame(sweep).to_csv(config.MODELS_DIR / "outbreak_threshold_sweep.csv", index=False)
    sweep_table = pd.DataFrame(sweep)
    print("\nthreshold sweep at h=1 (the settings the application offers):")
    for _, r in sweep_table.iterrows():
        star = "  <- prespecified, reported" if r.percentile == int(config.OUTBREAK_PERCENTILE * 100) else ""
        print(f"    {int(r.percentile)}th: base {r.base_rate:.3f}  sens {r.sensitivity:.3f}  "
              f"prec {r.precision:.3f}  lift {r.precision_lift_over_base:.1f}x{star}")
    o1 = pd.concat(per_rows).query("horizon == 1")
    small = o1["threshold_count"] <= SMALL_COUNT
    print(f"\nper-100k cross-check: {int(small.sum())} of 77 provinces have a 90th percentile count "
          f"threshold <= {SMALL_COUNT} (median count {o1.threshold_count.median():.0f}, "
          f"median per-100k {o1.threshold_per100k.median():.1f}); their alerts are cross-read on the "
          f"incidence scale. wrote outbreak_perprovince.csv + outbreak_ci.csv")


if __name__ == "__main__":
    main()
