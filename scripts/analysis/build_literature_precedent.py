import os

for env_name, env_value in {
    "OMP_NUM_THREADS": "1",
    "MKL_THREADING_LAYER": "GNU",
    "KMP_DUPLICATE_LIB_OK": "TRUE",
}.items():
    os.environ.setdefault(env_name, env_value)

import pandas as pd

from src import config

FAMILY_WINS = {
    "Random Forest": (
        ["33064770", "32970674", "35584963", "29665781", "38509486",
         "36091345", "40426104", "42163122", "38535557", "42082932"],
        "Benedum 2020; Zhao 2020; Roster 2022; Carvajal 2018; Kuo 2024; "
        "Ismail 2022; Al Mobin 2025; Akther 2026; Altassan 2024; Satoto 2026",
    ),
    "Ensemble": (
        ["41200242", "41022038", "40211309", "31712420", "29298320",
         "40802689", "41862508", "39559512", "42504217", "33424081"],
        "Mills 2025; Draidi Areed 2025; Chen 2025; Johansson 2019; Buczak 2018; "
        "Wu 2025; Murph 2026; Lu 2024; Abdi 2026; Sharma 2021",
    ),
    "LSTM": (
        ["31936708", "36380258", "35696432", "36901139", "40211309",
         "40075398", "42424306", "41953901"],
        "Xu 2020; Kakarla 2022; Nguyen 2022; Majeed 2023; Chen 2025 (Rio); "
        "Chen 2025 (Brazil); Eligado 2026; Shiddik 2026",
    ),
    "XGBoost": (
        ["42520067", "42258012", "42022631", "41087476", "38668533", "37926755"],
        "Suttirat 2026 (Thailand, 77 provinces); Tuan 2026; Chowdhury 2026; "
        "Liu 2025; Tian 2024; Ong 2023",
    ),
    "Bayesian": (
        ["40840486", "30016319", "22927252"],
        "Fletcher 2025; Lowe 2018; Lowe 2012",
    ),
    "NB-GLM": (
        ["32164548", "39453277", "41894525"],
        "Polwiang 2020 (Bangkok); Tuan 2024; Sesay 2026",
    ),
    "ANN": (["41132316", "42441564"], "Olana 2025; Al Mobin 2026"),
    "LightGBM": (["40352319"], "Rahman 2025"),
    "Seasonal baseline": ([], "searched, none found"),
    "Random walk": ([], "searched, none found"),
}

ARM_FAMILY = {
    "seasonal_median": "Seasonal baseline",
    "seasonal_naive": "Seasonal baseline",
    "random_walk": "Random walk",
    "nb_glm": "NB-GLM",
    "bayes": "Bayesian",
    "random_forest": "Random Forest",
    "lightgbm": "LightGBM",
    "quantile_lgbm": "LightGBM",
    "xgboost": "XGBoost",
    "lstm": "LSTM",
    "ann": "ANN",
    "ens_mldl": "Ensemble",
    "ens_all": "Ensemble",
}

REFUTED = [
    ("33661904", "Ensemble / Bayesian", "best arm was a single model, not the ensemble"),
    ("41053183", "LSTM", "claim did not survive the abstract"),
    ("41536441", "LSTM", "metrics computed on a test set containing TimeGAN-generated samples"),
    ("41893409", "LSTM / ANN", "winner was a hybrid Bayesian deep-learning system, not the plain arm"),
    ("42599321", "XGBoost", "XGBoost was not the best-performing model in that study"),
    ("29608586", "NB-GLM", "best model was a Poisson-link GAM, not a negative-binomial GLM"),
]


def main():
    rows = []
    for arm, family in ARM_FAMILY.items():
        pmids, refs = FAMILY_WINS[family]
        shared = [a for a, f in ARM_FAMILY.items() if f == family]
        rows.append(
            {
                "model": arm,
                "family_searched": family,
                "n_studies": len(pmids),
                "shares_family_with": ";".join(a for a in shared if a != arm) or "",
                "searched": True,
                "pmids": ";".join(pmids),
                "references": refs,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(config.MODELS_DIR / "literature_precedent.csv", index=False)

    print(out[["model", "family_searched", "n_studies", "shares_family_with"]].to_string(index=False))
    distinct = {p for pmids, _ in FAMILY_WINS.values() for p in pmids}
    dupes = {p for p in distinct
             if sum(p in pmids for pmids, _ in FAMILY_WINS.values()) > 1}
    print(f"\n  {out.n_studies.sum()} model-level entries over "
          f"{len(distinct)} distinct confirmed studies")
    if dupes:
        print(f"  {len(dupes)} study/studies claimed by more than one family; the inclusion rule "
              f"says one family is named best per study, so each of these is unresolved:")
        for p in sorted(dupes):
            fams = [f for f, (pm, _) in FAMILY_WINS.items() if p in pm]
            print(f"    PMID {p}  claimed by {' and '.join(sorted(fams))}")
    print(f"  {len(REFUTED)} candidate records excluded after checking:")
    for pmid, fam, why in REFUTED:
        print(f"    PMID {pmid}  ({fam}): {why}")
    zero = out[out.n_studies == 0].model.tolist()
    print(f"\n  models with no published precedent (searched, none found): {', '.join(zero)}")


if __name__ == "__main__":
    main()
