from __future__ import annotations

from pathlib import Path
from functools import lru_cache
import pandas as pd

from src import config

ROOT = config.ROOT
DATA_PATH = config.DATA_XLSX


GADM_URL = "https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_THA_1.json.zip"
GADM_MD5 = "6d513cc1a6b50d1e2647b45dbdee17dc"


def ensure_boundaries(path) -> Path:
    path = Path(path)
    if path.exists():
        return path
    import hashlib
    import io
    import urllib.request
    import zipfile
    with urllib.request.urlopen(GADM_URL, timeout=120) as response:
        raw = zipfile.ZipFile(io.BytesIO(response.read())).read(path.name)
    if hashlib.md5(raw).hexdigest() != GADM_MD5:
        raise ValueError(f"the file served at {GADM_URL} is not the one this study used; "
                         f"download gadm41_THA_1.json from https://gadm.org/ into {path.parent}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return path

DISEASE_COLS = ["df", "dhf", "dss", "cf", "hfmd"]
TARGET_PARTS = config.TARGET_COMPONENTS

CLIMATE_COLS = ["temp_mean", "rh_mean", "total_precip_mm"]
CLIMATE_DRIVERS = CLIMATE_COLS


IDENT_COLS = ["year", "month", "week", "week_start", "week_end", "province", "p_code"]
STATIC_SRC = ["population", "area_km2"]

TRENDS_WEEKLY_SHEET = "weekly data"
TRENDS_PROVINCE_SHEET = "province data"
TRENDS_WEEKLY = {"Year": "year", "Month": "month", "Epi week": "week", "Week start": "week_start",
                  "Week end": "week_end", "Health region": "h_region", "P-code": "p_code",
                  "Province": "province", "Dengue fever (DF)": "df",
                  "Dengue haemorrhagic fever (DHF)": "dhf", "Dengue shock syndrome (DSS)": "dss",
                  "Chikungunya": "cf", "HFMD": "hfmd"}
TRENDS_PROVINCE = {"P-code": "p_code", "Centroid latitude": "centroid_lat",
                    "Centroid longitude": "centroid_lon", "Area (km²)": "area_km2"}
PROVINCE_NAMES = {"Buri Ram": "Buriram", "Chai Nat": "Chainat", "Chon Buri": "Chonburi",
                  "Lop Buri": "Lopburi", "Nong Bua Lam Phu": "Nong Bua Lamphu",
                  "Phangnga": "Phang Nga", "Prachin Buri": "Prachinburi", "Si Sa Ket": "Sisaket"}
WEATHER_COLS = ["temp_mean", "rh_mean", "total_precip_mm"]
WEATHER_SHEET = "weekly weather"
WEATHER_DICT_SHEET = "data dictionary"
WEATHER_COLUMNS = {"P-code": "p_code", "Week start": "week_start",
                    "Mean temperature (°C)": "temp_mean",
                    "Mean relative humidity (%)": "rh_mean",
                    "Total precipitation (mm)": "total_precip_mm"}
WEATHER_DICTIONARY = [
    ("P-code", "string", "TH10 to TH96",
     "Official Thai administrative code for the province, as in TRENDS.xlsx. Join key."),
    ("Week start", "date", "YYYY-MM-DD",
     "First calendar date of the epidemiological week, as in the weekly data sheet of TRENDS.xlsx. Join key."),
    ("Mean temperature (°C)", "numeric", "°C",
     "Mean of hourly 2 m air temperature over the epidemiological week at the province centroid, "
     "Open-Meteo historical weather archive, Asia/Bangkok time."),
    ("Mean relative humidity (%)", "numeric", "%",
     "Mean of hourly 2 m relative humidity over the epidemiological week at the province centroid, same source."),
    ("Total precipitation (mm)", "numeric", "mm",
     "Sum of hourly precipitation over the epidemiological week at the province centroid, same source."),
]


@lru_cache(maxsize=8)
def source_layout(path: str) -> str:
    sheets = pd.ExcelFile(path).sheet_names
    if TRENDS_WEEKLY_SHEET in sheets:
        return "trends"
    if "Data" in sheets:
        return "legacy"
    raise ValueError(f"{path}: neither a TRENDS workbook ({TRENDS_WEEKLY_SHEET!r} sheet) nor the "
                     f"legacy workbook ('Data' sheet); sheets are {sheets}")


@lru_cache(maxsize=8)
def read_source_cached(path: str) -> pd.DataFrame:
    if source_layout(path) == "legacy":
        return pd.read_excel(path, sheet_name="Data", header=1)
    weekly = pd.read_excel(path, sheet_name=TRENDS_WEEKLY_SHEET).rename(columns=TRENDS_WEEKLY)
    prov = pd.read_excel(path, sheet_name=TRENDS_PROVINCE_SHEET).rename(columns=TRENDS_PROVINCE)
    pop_cols = [c for c in prov.columns if str(c).startswith("Population ")]
    pop = prov.melt(id_vars=["p_code"], value_vars=pop_cols, var_name="year", value_name="population")
    pop["year"] = pop["year"].str.replace("Population ", "", regex=False).astype(int)
    df = weekly.merge(pop, on=["p_code", "year"], how="left", validate="many_to_one")
    df = df.merge(prov[["p_code", "centroid_lat", "centroid_lon", "area_km2"]], on="p_code",
                  how="left", validate="many_to_one")
    if df["population"].isna().any():
        bad = sorted(df.loc[df["population"].isna(), "year"].unique())
        raise ValueError(f"{path}: no population column for year(s) {bad} in {TRENDS_PROVINCE_SHEET!r}")
    df["province"] = df["province"].replace(PROVINCE_NAMES)
    df["week_start"] = pd.to_datetime(df["week_start"])
    df["week_end"] = pd.to_datetime(df["week_end"])
    wx = read_weather()
    df = df.merge(wx, on=["p_code", "week_start"], how="left", validate="one_to_one")
    if df[WEATHER_COLS].isna().any().any():
        n = int(df[WEATHER_COLS].isna().any(axis=1).sum())
        raise ValueError(f"{config.WEATHER_XLSX}: {n} province-week(s) of the panel have no weather row")
    return df


def read_weather(path: str | Path | None = None) -> pd.DataFrame:
    wpath = Path(path) if path is not None else Path(config.WEATHER_XLSX)
    if not wpath.exists():
        raise FileNotFoundError(
            f"{wpath} is missing. The deposited workbook carries no weather; put the weather workbook "
            f"there (see README: the deposited workbook, or `python -m scripts.analysis.fetch_weather` "
            f"to regenerate an approximation from Open-Meteo).")
    wx = pd.read_excel(wpath, sheet_name=WEATHER_SHEET)
    missing = [c for c in WEATHER_COLUMNS if c not in wx.columns]
    extra = [c for c in wx.columns if c not in WEATHER_COLUMNS]
    if missing or extra:
        raise ValueError(f"{wpath}: sheet {WEATHER_SHEET!r} must carry exactly {list(WEATHER_COLUMNS)}; "
                         f"missing {missing}, unexpected {extra}")
    wx = wx.rename(columns=WEATHER_COLUMNS)
    wx["week_start"] = pd.to_datetime(wx["week_start"])
    return wx[["p_code", "week_start"] + WEATHER_COLS]


def write_weather(wx: pd.DataFrame, path: str | Path) -> None:
    out = wx[["p_code", "week_start"] + WEATHER_COLS].copy()
    out["week_start"] = pd.to_datetime(out["week_start"])
    out = (out.sort_values(["p_code", "week_start"]).reset_index(drop=True)
              .rename(columns={v: k for k, v in WEATHER_COLUMNS.items()}))
    dic = pd.DataFrame([(v, WEATHER_SHEET, ty, u, d) for v, ty, u, d in WEATHER_DICTIONARY],
                       columns=["variable", "sheet", "type", "unit", "definition"])
    with pd.ExcelWriter(path, engine="openpyxl", date_format="YYYY-MM-DD", datetime_format="YYYY-MM-DD") as xw:
        out.to_excel(xw, sheet_name=WEATHER_SHEET, index=False)
        dic.to_excel(xw, sheet_name=WEATHER_DICT_SHEET, index=False)


def read_source(path: str | Path | None = None) -> pd.DataFrame:
    return read_source_cached(str(Path(path) if path is not None else DATA_PATH)).copy()


def province_regions(path: str | Path | None = None) -> pd.DataFrame:
    return (read_source(path)[["province", "h_region"]].drop_duplicates()
            .sort_values("province").reset_index(drop=True))


@lru_cache(maxsize=4)
def weeks_in_year_lookup(path: str | None = None) -> tuple:
    path = Path(path) if path is not None else DATA_PATH
    cal = read_source(path)[["year", "week"]]
    return tuple(sorted(cal.groupby("year")["week"].max().items()))


def attach_calendar(df: pd.DataFrame, path=None) -> pd.DataFrame:
    lut = dict(weeks_in_year_lookup(str(path) if path else None))
    unknown = set(df["year"].unique()) - set(lut)
    if unknown:
        raise ValueError(
            f"year(s) {sorted(unknown)} are not in the source epi calendar. weeks_in_year must "
            f"come from the calendar, not from the rows present, see weeks_in_year_lookup().")
    df["weeks_in_year"] = df["year"].map(lut).astype(int)
    df["woy_frac"] = df["week"] / df["weeks_in_year"]
    return df


def load_panel(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path) if path is not None else DATA_PATH
    df = read_source(path)

    df["week_start"] = pd.to_datetime(df["week_start"])
    df["week_end"] = pd.to_datetime(df["week_end"])
    df = df.sort_values(["province", "week_start"]).reset_index(drop=True)

    df["y"] = df[TARGET_PARTS].sum(axis=1)
    df["incidence"] = df["y"] / df["population"] * 100_000

    df["province_code"] = pd.Categorical(df["p_code"].astype(str))
    df["pop_density"] = df["population"] / df["area_km2"]

    df = attach_calendar(df, path)

    keep = (IDENT_COLS + STATIC_SRC + DISEASE_COLS + CLIMATE_COLS +
            ["y", "incidence", "province_code", "pop_density", "weeks_in_year", "woy_frac"])
    return df[keep].copy()


def province_coords(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path) if path is not None else DATA_PATH
    raw = read_source(path)[["province", "centroid_lat", "centroid_lon"]]
    return raw.groupby("province", as_index=False).first()


def national(df: pd.DataFrame) -> pd.DataFrame:
    agg = (df.groupby(["year", "week", "week_start", "week_end", "weeks_in_year"], as_index=False)
             .agg(df=("df", "sum"), dhf=("dhf", "sum"), dss=("dss", "sum"),
                  y=("y", "sum"), cf=("cf", "sum"), hfmd=("hfmd", "sum"),
                  population=("population", "sum"),
                  **{c: (c, "mean") for c in CLIMATE_COLS}))
    agg["incidence"] = agg["y"] / agg["population"] * 100_000
    agg["woy_frac"] = agg["week"] / agg["weeks_in_year"]
    return agg.sort_values("week_start").reset_index(drop=True)


def province_meta(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("province")
    meta = pd.DataFrame({
        "p_code": g["p_code"].first(),
        "population": g["population"].last(),
        "area_km2": g["area_km2"].first(),
        "pop_density": g["pop_density"].last(),
        "total_dengue": g["y"].sum(),
        "n_weeks": g.size(),
    })
    yearly = (df.groupby(["province", "year"])
                .agg(y=("y", "sum"), pop=("population", "first")))
    yearly["inc"] = yearly["y"] / yearly["pop"] * 100_000
    meta["mean_annual_incidence"] = yearly.groupby("province")["inc"].mean()
    return meta.reset_index()


def incidence_tercile(meta: pd.DataFrame) -> pd.Series:
    return pd.qcut(
        meta.set_index("province")["mean_annual_incidence"],
        3,
        labels=["low", "medium", "high"],
    )


def temporal_train_mask(df: pd.DataFrame, frac: float | None = None) -> pd.Series:
    frac = (1.0 - config.HOLDOUT_FRAC) if frac is None else frac
    rank = df.groupby("province")["week_start"].rank(method="first")
    n = df.groupby("province")["week_start"].transform("size")
    return rank <= (frac * n)


def thai_epiweeks(year: int):
    jan1 = pd.Timestamp(year, 1, 1)
    dec31 = pd.Timestamp(year, 12, 31)
    sat = jan1 + pd.Timedelta(days=(5 - jan1.dayofweek) % 7)
    if sat.day < 4:
        sat += pd.Timedelta(days=7)
    start = max(sat - pd.Timedelta(days=6), jan1)
    out = []
    while start <= dec31:
        end = min(start + pd.Timedelta(days=(5 - start.dayofweek) % 7), dec31)
        out.append((start, end))
        start = end + pd.Timedelta(days=1)
    return out


def next_epiweeks(after, n: int):
    after = pd.Timestamp(after)
    grid, y = [], after.year
    while len(grid) < n + 60:
        grid += thai_epiweeks(y)
        y += 1
    later = [w for w in grid if w[0] > after]
    return later[:n]


def epiweek_selftest(panel=None):
    p = load_panel() if panel is None else panel
    o = (p.groupby(["year", "week"])
           .agg(start=("week_start", "first"), end=("week_end", "first")).reset_index())
    bad = []
    for y in sorted(o["year"].unique()):
        gen = thai_epiweeks(int(y))
        act = o[o["year"] == y].sort_values("week")
        if len(gen) != len(act):
            bad.append((y, "length", len(gen), len(act)))
            continue
        for i, (g, s, e) in enumerate(zip(gen, act["start"], act["end"])):
            if g[0] != s or g[1] != e:
                bad.append((int(y), i + 1, str(g[0].date()), str(s.date())))
    assert not bad, f"thai_epiweeks does not reproduce the published calendar: {bad[:5]}"
    return len(o)
