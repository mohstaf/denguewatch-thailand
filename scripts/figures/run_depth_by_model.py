import os

for env_name, env_value in {
    "OMP_NUM_THREADS": "1",
    "MKL_THREADING_LAYER": "GNU",
    "KMP_DUPLICATE_LIB_OK": "TRUE",
}.items():
    os.environ.setdefault(env_name, env_value)

import matplotlib

matplotlib.use("Agg")

import pandas as pd

from src import config
from scripts.figures import figures, style


def main():
    tie = pd.read_csv(config.MODELS_DIR / "phase6_depth_13_models_tie.csv")
    byh = pd.read_csv(config.MODELS_DIR / "phase6_depth_13_models_by_horizon.csv")
    lit = pd.read_csv(config.MODELS_DIR / "literature_precedent.csv")

    missing = set(figures.F4_NAME) - set(tie["model"])
    assert not missing, f"depth grid is missing {sorted(missing)}"
    missing = set(figures.F4_NAME) - set(lit["model"])
    assert not missing, f"precedent table is missing {sorted(missing)}"

    for path in style.save(figures.fig11_depth_by_model(tie, byh, lit), "f11_depth_by_model"):
        print(f"  wrote {path}")

    for path in style.save(figures.fig12_depth_grid(tie, byh), "f12_depth_grid"):
        print(f"  wrote {path}")


if __name__ == "__main__":
    main()
