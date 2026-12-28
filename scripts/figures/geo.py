from __future__ import annotations

import re
import pandas as pd
from src import config

ROOT = config.ROOT
GADM_PATH = ROOT / "geo" / "gadm41_THA_1.json"

ALIASES = {"bangkokmetropolis": "bangkok"}


def plain_name(name: str) -> str:
    return re.sub(r"[^a-z]", "", str(name).lower())


def load_boundaries(panel_provinces: list[str] | None = None):
    import geopandas as gpd

    from src import data
    gdf = gpd.read_file(data.ensure_boundaries(GADM_PATH))[["NAME_1", "geometry"]].copy()
    gdf["key"] = gdf["NAME_1"].map(plain_name).replace(ALIASES)

    if panel_provinces is None:
        panel_provinces = sorted(data.load_panel()["province"].unique())
    lookup = {join_key(p): p for p in panel_provinces}

    gdf["province"] = gdf["key"].map(lookup)
    missing = gdf["province"].isna().sum()
    if missing:
        bad = gdf.loc[gdf["province"].isna(), "NAME_1"].tolist()
        raise ValueError(f"{missing} GADM provinces failed to join: {bad}")
    return gdf[["province", "geometry"]].reset_index(drop=True)


def join_key(p: str) -> str:
    n = plain_name(p)
    return ALIASES.get(n, n)


def attach(gdf, series: pd.Series, name: str = "value"):
    s = series.rename(name).reset_index()
    s.columns = ["province", name]
    return gdf.merge(s, on="province", how="left")
