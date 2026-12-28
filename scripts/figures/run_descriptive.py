import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_THREADING_LAYER", "GNU")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from src import data, surveillance, controls as C, lag_diagnostics as LD
from scripts.figures import figures, style


def main():
    p = data.load_panel()

    print("[0/4] Figure 1 (dengue in Thailand), training rows only ...")
    fig, prov1 = figures.fig01_dengue_in_thailand(p)
    style.save(fig, "f01_dengue_in_thailand")
    prov1.to_csv("models/fig1_province_values.csv", index=False)
    print("  wrote figures/main/pdf,png/f01_dengue_in_thailand + models/fig1_province_values.csv")

    print("[1/4] Figure 2 (climate and dengue), training rows only ...")
    fig, _ = figures.fig02_climate_and_dengue(p)
    style.save(fig, "f02_climate_and_dengue")
    print("  wrote figures/main/pdf,png/f02_climate_and_dengue")

    print("\n[2/4] surveillance-quality flags (structural zeros, >4sigma shifts, bottom-decile HFMD) ...")
    flags = surveillance.surveillance_flags(p, training_only=True)
    flags.to_csv("models/surveillance_flags.csv", index=False)
    print(surveillance.summary(flags).to_string(index=False))

    print("\n[3/4] chikungunya sparsity (per-province non-zero weeks + outbreak share) ...")
    per, nat = C.cf_sparsity(p)
    per.to_csv("models/cf_sparsity_by_province.csv", index=False)
    print(f"  zero-week fraction: {100*nat['zero_week_frac']:.1f}%   "
          f"median non-zero weeks/province: {nat['median_nonzero_weeks']}   "
          f"provinces with <20 non-zero weeks: {nat['provinces_under_20_nonzero_weeks']}/77")
    print(f"  outbreak years {nat['outbreak_years']} carry {100*nat['outbreak_case_share']:.1f}% of cf cases")

    print("\n[4/4] per-province CCF peak lag (median across provinces + distribution) ...")
    d = LD.anomaly_panel(p, training_only=True)
    per_prov, dist = LD.peak_lag_by_province(d)
    per_prov.to_csv("models/lag_peak_by_province.csv", index=False)
    med = dist[dist.lag == "MEDIAN"]
    for _, r in med.iterrows():
        print(f"  {r['driver']:16} median peak lag across provinces = {r['n_provinces']:.0f} wk")

    print("\nAll descriptive outputs written from training rows only.")


if __name__ == "__main__":
    main()
