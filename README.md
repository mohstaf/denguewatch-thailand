# DengueWatch

Analysis code for the study "Data depth and forecast horizon across modelling scales in a deployed
machine learning dengue early warning system for Thailand".

The study compares 13 forecasting models for weekly dengue cases in all 77 provinces of Thailand, 1 to
13 weeks ahead. The models are trained on 2016 to 2023 and tested on 2024 and 2025, with 1 to 8 years
of training data and at three modelling scales. The selected model runs in the DengueWatch application
at https://denguewatch-thailand.streamlit.app/.

## Data

- **`TRENDS.xlsx`**, the surveillance dataset. Download it from https://doi.org/10.5281/zenodo.20269896
  and place it in the repository root.
- **`weather.xlsx`**, weekly temperature, relative humidity and rainfall for each province, from the
  Open-Meteo historical weather archive (https://open-meteo.com/). Included. `scripts/analysis/fetch_weather.py` retrieves the same
  series again, but the archive has been revised since, so use the included file to reproduce the paper.
- **Province boundaries** from GADM 4.1 (https://gadm.org/), used for the maps. They are downloaded
  automatically from GADM into `geo/` the first time a map is drawn, and checked against the file
  the study used. They are not included here because GADM's licence does not allow redistribution.

## Installation

Python 3.13 and R with the INLA package (https://www.r-inla.org/), which fits the Bayesian model.

    pip install -r requirements.txt
    export OMP_NUM_THREADS=1 MKL_THREADING_LAYER=GNU KMP_DUPLICATE_LIB_OK=TRUE

Run every command from the repository root. Results are written to `models/` and figures to `figures/`.

## Reproducing the results

Run the steps in this order, because each reads what the earlier ones write.

    # 1. fit and compare the models (the first step takes about a day and can be resumed)
    python -m src.run_phase3
    python -m src.run_bayes_only
    python -m scripts.analysis.run_select
    python -m scripts.analysis.run_combine
    python -m scripts.analysis.run_outbreak
    python -m scripts.analysis.run_forecast

    # 2. modelling scale and forecast horizon
    python -m scripts.analysis.build_literature_precedent
    python -m scripts.analysis.run_scope
    python -m scripts.analysis.run_scopecomb
    python -m scripts.analysis.run_scope_dm
    python -m scripts.analysis.run_scope_region
    python -m scripts.analysis.run_horizon_choice

    # 3. data depth
    python -m scripts.analysis.run_depth
    python -m scripts.analysis.run_depth_wis
    python -m scripts.analysis.run_depth_perprov
    python -m scripts.analysis.run_depth_perprov_cv --stage all
    python -m scripts.analysis.run_depth_all_models
    python -m scripts.analysis.run_depth_nns
    python -m scripts.analysis.run_depth_bayes
    python -m scripts.analysis.run_depth_13_models
    python -m scripts.analysis.run_depth_13_models_tie

    # 4. figures
    python -m scripts.figures.run_interpret --shares
    python -m scripts.figures.run_interpret
    python -m scripts.figures.run_descriptive
    python -m scripts.figures.run_comparison
    python -m scripts.figures.run_results
    python -m scripts.figures.run_pdp
    python -m scripts.figures.run_controls
    python -m scripts.figures.run_depth_by_model

    # 5. remaining results
    python -m scripts.analysis.run_optimum
    python -m scripts.analysis.run_prune
    python -m scripts.analysis.run_pubtables
    python -m scripts.analysis.run_sensitivity
    python -m scripts.analysis.run_nn_seeds
    python -m scripts.supplementary.run_figS6

    # 6. post hoc checks
    python -m scripts.analysis.run_horizon_by_window
    python -m scripts.figures.run_backtest

The values printed in the paper's tables are written to `models/` as CSV files. Figure files are
numbered as in the analysis; in the paper they are numbered as follows.

| Figure file | Paper | | Figure file | Paper |
|---|---|---|---|---|
| Figures 1 to 4 | Figures 1 to 4 | | Figure 10 | Figure 10 |
| Figure 13 | Figure 5 | | Figure 5 | Figure S1 |
| Figure 7 | Figure 6 | | Figure 8 | Figure S2 |
| Figure 11 | Figure 7 | | Figure S4 | Figure S3 |
| Figure 12 | Figure 8 | | Figure S6 | Figure S4 |
| Figure 9 | Figure 9 | | Figure S7 | Figure S5 |

## Structure

- `src/` holds the data loading, predictors, models, accuracy measures and the main model comparison.
- `scripts/analysis/` holds the model selection, modelling scale, data depth and forecast horizon analyses.
- `scripts/figures/` and `scripts/supplementary/` draw the figures.

## Citation and licence

Please cite the paper and the dataset (https://doi.org/10.5281/zenodo.20269896) when using this code.
Released under the MIT License, see `LICENSE`.
