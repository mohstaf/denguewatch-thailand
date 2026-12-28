import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_THREADING_LAYER", "GNU")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
from src import data, controls as C
from scripts.figures import figures, style


def main():
    print("[1/5] loading panel + building within-province deseasonalised anomalies (training rows only) ...")
    p = data.load_panel()
    tr = data.temporal_train_mask(p)
    p = p[tr].copy()
    d_train = C.build_anomalies(p)
    d_excl = C.build_anomalies(p[~p.year.isin([2020, 2021, 2022])])

    print("[2/5] peak correlations (raw + deseasonalised), training & pandemic-excluded ...")
    frames = []
    for d, tag in [(d_train, "train_2016_2023"), (d_excl, "train_excl_covid")]:
        for des in (True, False):
            s = C.summary_table(d, deseason=des)
            s["period"] = tag
            s["deseason"] = des
            frames.append(s)
    summary = pd.concat(frames, ignore_index=True)
    summary.to_csv("models/control_climate_summary.csv", index=False)

    print("[3/5] deseasonalised temperature lag profiles with 95% province-cluster band ...")
    rng = np.random.default_rng(C.SEED)
    profile = pd.concat([C.lag_profile_ci(d_train, dis, "temp_mean", True, rng)
                         for dis in C.DISEASES], ignore_index=True)
    profile.to_csv("models/control_tempprofile_ci.csv", index=False)

    cm_frames, asym_rows = [], []
    for d, tag in [(d_train, "train_2016_2023"), (d_excl, "train_excl_covid")]:
        for ctl in ("hfmd", "cf"):
            cmv = C.disease_comovement(d, ctl, np.random.default_rng(C.SEED))
            cmv["period"] = tag
            cm_frames.append(cmv)
            a = C.comovement_asymmetry(cmv); a["period"] = tag
            asym_rows.append(a)
    comovement = pd.concat(cm_frames, ignore_index=True)
    comovement.to_csv("models/control_comovement.csv", index=False)
    pd.DataFrame(asym_rows).to_csv("models/control_comovement_asymmetry.csv", index=False)

    print("[4/5] negative-control outcome model (secondary) ...")
    ncrows = []
    for d, tag in [(d_train, "train_2016_2023"), (d_excl, "train_excl_covid")]:
        for dis, r in C.negative_control_outcome_model(d, already_training_only=True).items():
            ncrows.append({"disease": dis, "test_r2": r["test_r2"], "period": tag})
    pd.DataFrame(ncrows).to_csv("models/control_negcontrol_r2.csv", index=False)

    print("[5/5] Figure S4 ...")
    fig = figures.control_falsification(summary, profile, comovement)
    style.save(fig, "f22_control_falsification")

    sf = summary[summary.period == "train_2016_2023"]

    t = sf[sf.climate == "Temperature"]
    print("\nResults")
    print("Deseasonalised temperature correlation:")
    for dis in ["Dengue", "Chikungunya", "HFMD"]:
        r = t[(t.disease == dis) & (t.deseason)].iloc[0]
        rw = t[(t.disease == dis) & (~t.deseason)].iloc[0]
        print(f"  {dis:<12} raw {rw.r:+.2f}: deseason {r.r:+.2f} [{r.ci_lo:+.2f},{r.ci_hi:+.2f}]"
              f"  {'not negligible' if not r.negligible else 'negligible'}")
    print("\nNegative-control-outcome R^2 (secondary): "
          + ", ".join(f"{r['disease']} {r['test_r2']:+.2f}" for r in ncrows if r["period"] == "train_2016_2023"))
    print("\nAll control outputs written. The deployed model is unchanged.")


if __name__ == "__main__":
    main()
