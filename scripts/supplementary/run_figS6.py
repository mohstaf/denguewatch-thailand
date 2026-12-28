import os
for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)
import matplotlib
matplotlib.use("Agg")
import pandas as pd
from scripts.figures import figures, style
from src import config

M = config.MODELS_DIR


def main():
    fig = figures.figS6_data_requirements(
        pd.read_csv(M / "phase6_depth_by_horizon.csv"),
        pd.read_csv(M / "phase6_depth_wis.csv"),
        pd.read_csv(M / "phase6_depth_mae.csv"),
        pd.read_csv(M / "scope_dm_by_horizon.csv"),
        pd.read_csv(M / "scope_region_summary.csv"),
        pd.read_csv(M / "phase6_depth_perprov_detail.csv"),
        pd.read_csv(M / "phase6_depth_perprov_cv_arms.csv"),
        pd.read_csv(M / "prune_logo_oof_wis.csv"),
    )
    pdf, png = style.save(fig, "fS6_data_requirements")
    print(f"wrote:\n  {pdf}\n  {png}")

    fig7 = figures.figS7_horizon_choice(pd.read_csv(M / "horizon_choice.csv"))
    pdf7, png7 = style.save(fig7, "fS7_horizon_choice")
    print(f"wrote:\n  {pdf7}\n  {png7}")


if __name__ == "__main__":
    main()
