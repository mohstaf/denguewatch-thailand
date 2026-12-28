import os

for env_name, env_value in {"OMP_NUM_THREADS": "1", "MKL_THREADING_LAYER": "GNU", "KMP_DUPLICATE_LIB_OK": "TRUE"}.items():
    os.environ.setdefault(env_name, env_value)

import argparse
import json
import time
import urllib.parse
import urllib.request

import pandas as pd

from src import config, data

API = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = "temperature_2m,relative_humidity_2m,precipitation"
USER_AGENT = "dengue-ews-thailand/1.0 (fetch_weather)"


def fetch_hourly(lat, lon, year, retries=4):
    q = urllib.parse.urlencode({"latitude": f"{lat:.6f}", "longitude": f"{lon:.6f}",
                                "start_date": f"{year}-01-01", "end_date": f"{year}-12-31",
                                "hourly": HOURLY, "timezone": "Asia/Bangkok"})
    req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            j = json.loads(urllib.request.urlopen(req, timeout=120).read().decode())
            h = pd.DataFrame(j["hourly"])
            h["time"] = pd.to_datetime(h["time"])
            return h
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))
            last = e
    raise last


def aggregate(hourly, weeks):
    rows = []
    for ws, we in weeks:
        w = hourly[(hourly["time"] >= ws) & (hourly["time"] < we + pd.Timedelta(days=1))]
        rows.append({"week_start": ws, "temp_mean": round(float(w["temperature_2m"].mean()), 1),
                     "rh_mean": round(float(w["relative_humidity_2m"].mean()), 1),
                     "total_precip_mm": round(float(w["precipitation"].sum()), 1)})
    return rows


def build(provinces=None, years=None, pause=1.0, log=print):
    src = data.read_source()
    src["week_start"] = pd.to_datetime(src["week_start"])
    src["week_end"] = pd.to_datetime(src["week_end"])
    keys = src[["p_code", "province", "centroid_lat", "centroid_lon"]].drop_duplicates("p_code")
    if provinces:
        keys = keys[keys["p_code"].isin(provinces)]
    all_years = sorted(src["year"].unique())
    if years:
        all_years = [y for y in all_years if y in years]
    out, n = [], 0
    for _, k in keys.iterrows():
        for y in all_years:
            wk = src[(src["p_code"] == k["p_code"]) & (src["year"] == y)]
            weeks = list(zip(wk["week_start"], wk["week_end"]))
            h = fetch_hourly(float(k["centroid_lat"]), float(k["centroid_lon"]), int(y))
            for r in aggregate(h, weeks):
                out.append({"p_code": k["p_code"], **r})
            n += 1
            log(f"  {k['province']:18s} {y}  ({n} request{'s' if n != 1 else ''})")
            time.sleep(pause)
    return pd.DataFrame(out).sort_values(["p_code", "week_start"]).reset_index(drop=True)


def compare(fresh, existing, log=print):
    ex = data.read_weather(existing)
    m = fresh.merge(ex, on=["p_code", "week_start"], suffixes=("_fresh", "_record"))
    log(f"{len(m)} province-weeks compared against {existing}")
    for c in data.WEATHER_COLS:
        d = (m[f"{c}_fresh"] - m[f"{c}_record"]).abs()
        log(f"  {c:16s} max |diff| {d.max():.2f}   mean |diff| {d.mean():.3f}   exact {(d < 1e-9).mean() * 100:.1f}%")
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(config.WEATHER_XLSX), help="where to write the workbook")
    ap.add_argument("--provinces", default="", help="comma-separated p_codes, default all 77")
    ap.add_argument("--years", default="", help="comma-separated years, default all")
    ap.add_argument("--pause", type=float, default=1.0, help="seconds between requests")
    ap.add_argument("--check", action="store_true",
                    help="fetch, compare with the existing table at --out, and do not overwrite it")
    a = ap.parse_args()
    provinces = [p for p in a.provinces.split(",") if p] or None
    years = [int(y) for y in a.years.split(",") if y] or None
    fresh = build(provinces, years, a.pause)
    if a.check:
        if not os.path.exists(a.out):
            raise SystemExit(f"--check needs an existing table at {a.out}")
        compare(fresh, a.out)
        return
    if os.path.exists(a.out) and (provinces or years):
        raise SystemExit(f"{a.out} exists; a partial fetch would truncate it. Use --out for a new file.")
    data.write_weather(fresh, a.out)
    print(f"wrote {a.out}: {len(fresh)} province-weeks, {fresh['p_code'].nunique()} provinces")


if __name__ == "__main__":
    main()
