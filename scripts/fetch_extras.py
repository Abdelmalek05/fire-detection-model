"""Fetch the inputs for the extended dataset that need no API key.

    python scripts/fetch_extras.py soil      # ERA5-Land soil moisture 2012-2026
    python scripts/fetch_extras.py land      # country + WorldCover per cell
    python scripts/fetch_extras.py weather   # 2026 weather, quota-limited
    python scripts/fetch_extras.py archive   # 2026 weather from the archive, minutes

Needs `pip install omfiles rasterio shapely pyshp` on top of
requirements.txt. Everything is cached under data/, rerunning resumes.

Soil moisture is read from Open-Meteo's public bucket rather than its API:
the API bills by cells x days, and this job would take weeks of free quota.
"""
import argparse
import io
import time
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DATA = Path("data")
BUCKET = "https://openmeteo.s3.amazonaws.com/data/copernicus_era5_land"
SOIL = {"soil_moisture_0_to_7cm": "soil_moisture_0_7cm",
        "soil_moisture_7_to_28cm": "soil_moisture_7_28cm"}
CHUNK_HOURS = 504                       # bucket files after 2021 hold 21 days
WORLDCOVER = ("/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/"
              "v200/2021/map/ESA_WorldCover_10m_2021_v200_{}_Map.tif")
CLASSES = {10: "lc_tree", 20: "lc_shrub", 30: "lc_grass", 40: "lc_crop",
           50: "lc_built", 60: "lc_bare", 80: "lc_water"}
COUNTRIES = "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries.zip"
HALF = 0.05


def universe():
    """The frozen cell list, in the order the weather chunks are indexed by."""
    path = DATA / "interim" / "universe.parquet"
    if not path.exists():
        base = pd.read_parquet(DATA / "published" / "dataset.parquet")
        path.parent.mkdir(parents=True, exist_ok=True)
        (base[["cell_id", "lat", "lon"]].drop_duplicates("cell_id")
            .sort_values("cell_id").to_parquet(path, index=False))
    return pd.read_parquet(path)


class Blocks:
    """The two calls OmFileReader makes, over plain HTTPS in 256 KB blocks.

    The reader asks for ~1.5 KB at a time, one request each. The study area is
    nearly contiguous on disk, so larger cached blocks are over 10x faster.
    """
    SIZE = 1 << 18

    def __init__(self):
        self.seen = {}
        self.http = requests.Session()
        self.http.mount("https://", HTTPAdapter(max_retries=Retry(5, backoff_factor=1)))

    def size(self, path):
        r = self.http.head(path, timeout=60)
        r.raise_for_status()
        return int(r.headers["Content-Length"])

    def cat_file(self, path, start, end, **_):
        first, last = start // self.SIZE, (end - 1) // self.SIZE
        for i in range(first, last + 1):
            if i not in self.seen:
                span = f"bytes={i * self.SIZE}-{(i + 1) * self.SIZE - 1}"
                r = self.http.get(path, headers={"Range": span}, timeout=60)
                r.raise_for_status()
                self.seen[i] = r.content
        data = b"".join(self.seen[i] for i in range(first, last + 1))
        return data[start - first * self.SIZE:end - first * self.SIZE]


def read_om(key, ilat, ilon, hours):
    """Hourly (cells, hours) from one .om file, read as one small block."""
    from omfiles import OmFileReader
    with OmFileReader.from_fsspec(Blocks(), f"{BUCKET}/{key}") as f:
        la, lo = slice(ilat.min() - 1, ilat.max() + 2), slice(ilon.min() - 1, ilon.max() + 2)
        block = np.asarray(f[la, lo, hours])
    y, x = ilat - la.start, ilon - lo.start
    out = block[y, x].astype(float)
    # Cell centres just offshore have no land value: use the nearest land cells.
    for i in np.flatnonzero(np.isnan(out).all(axis=1)):
        near = block[y[i] - 1:y[i] + 2, x[i] - 1:x[i] + 2].reshape(9, -1)
        near = near[~np.isnan(near).all(axis=1)]
        if len(near):
            out[i] = near.mean(axis=0)
    return out


def soil_year(year, uni):
    dest = DATA / "raw" / "soil" / f"{year}.parquet"
    if dest.exists():
        return
    ilat = np.round((uni.lat.to_numpy() + 90) * 10).astype(int)
    ilon = np.round((uni.lon.to_numpy() + 180) * 10).astype(int)
    # Local midnight is 23:00 UTC the day before (Algiers is UTC+1, no DST).
    first = pd.Timestamp(f"{year}-05-31 23:00")
    n_hours = 153 * 24
    stamp = int(first.timestamp() // 3600)
    frames = {}
    for var, name in SOIL.items():
        if year <= 2021:
            h0 = int((first - pd.Timestamp(f"{year}-01-01")).total_seconds() // 3600)
            hourly = read_om(f"{var}/year_{year}.om", ilat, ilon, slice(h0, h0 + n_hours))
        else:
            parts, t = [], stamp
            while t < stamp + n_hours:
                c, off = divmod(t, CHUNK_HOURS)
                take = min(CHUNK_HOURS - off, stamp + n_hours - t)
                parts.append((f"{var}/chunk_{c}.om", slice(off, off + take)))
                t += take
            with ThreadPoolExecutor(8) as ex:
                hourly = np.concatenate(
                    list(ex.map(lambda p: read_om(p[0], ilat, ilon, p[1]), parts)), axis=1)
        assert hourly.shape == (len(uni), n_hours), hourly.shape
        frames[name] = hourly.reshape(len(uni), 153, 24).mean(axis=2).ravel()
    days = pd.date_range(f"{year}-06-01", f"{year}-10-31")
    out = pd.DataFrame({"cell_id": np.repeat(uni.cell_id.to_numpy(), 153),
                        "date": np.tile(days, len(uni)), **frames})
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(dest)
    print(f"  {year} soil moisture ok, {out.soil_moisture_0_7cm.isna().mean():.2%} missing", flush=True)


def soil(uni):
    for year in range(2012, 2027):
        soil_year(year, uni)
    out = pd.concat(pd.read_parquet(p) for p in sorted((DATA / "raw" / "soil").glob("*.parquet")))
    out.to_parquet(DATA / "interim" / "soil_moisture.parquet", index=False)


def land_cover_tile(tile, cells):
    """WorldCover class shares per cell, read at ~80 m, which leaves >15,000
    pixels per cell."""
    import rasterio
    from rasterio.windows import from_bounds
    rows = []
    with rasterio.open(WORLDCOVER.format(tile), overview_level=2) as src:
        for c in cells.itertuples():
            px = src.read(1, window=from_bounds(c.lon - HALF, c.lat - HALF, c.lon + HALF,
                                                c.lat + HALF, src.transform))
            rows.append((c.cell_id, *[(px == k).sum() for k in CLASSES], (px > 0).sum()))
    return rows


def land(uni):
    import shapely
    from shapely.geometry import box
    zf = DATA / "raw" / "ne_10m_admin_0_countries.zip"
    if not zf.exists():
        zf.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(COUNTRIES, timeout=120)
        r.raise_for_status()
        zf.write_bytes(r.content)
    polys = read_countries(zf)
    country = []
    for c in uni.itertuples():
        cell = box(c.lon - HALF, c.lat - HALF, c.lon + HALF, c.lat + HALF)
        area = {iso: shapely.intersection(cell, g).area for iso, g in polys.items()}
        best = max(area, key=area.get)
        country.append(best if area[best] > 0 else None)

    # A cell can straddle WorldCover's 3-degree tiles, so add up every overlap.
    jobs = {}
    for c in uni.itertuples():
        for la in {np.floor((c.lat + s * HALF * .999) / 3) * 3 for s in (-1, 1)}:
            for lo in {np.floor((c.lon + s * HALF * .999) / 3) * 3 for s in (-1, 1)}:
                tile = f"N{int(la):02d}{'E' if lo >= 0 else 'W'}{int(abs(lo)):03d}"
                jobs.setdefault(tile, []).append(c)
    with ThreadPoolExecutor(4) as ex:
        rows = [r for rs in ex.map(lambda kv: land_cover_tile(kv[0], pd.DataFrame(kv[1])), jobs.items())
                for r in rs]
    lc = pd.DataFrame(rows, columns=["cell_id", *CLASSES.values(), "n"]).groupby("cell_id").sum()
    lc = lc[list(CLASSES.values())].div(lc.n, axis=0).round(4).reset_index()
    out = uni[["cell_id"]].assign(country=country).merge(lc, on="cell_id", how="left")
    out.to_parquet(DATA / "interim" / "land.parquet", index=False)
    print(out.country.value_counts(dropna=False).to_string())
    print(out.describe().T[["mean", "max"]].to_string())


def read_countries(zf):
    """Country polygons that can touch the study area, as {ISO3: geometry}."""
    import shapefile
    from shapely.geometry import shape
    with zipfile.ZipFile(zf) as z:
        part = {e: io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith(e))))
                for e in (".shp", ".dbf", ".shx")}
    r = shapefile.Reader(shp=part[".shp"], dbf=part[".dbf"], shx=part[".shx"])
    return {s.record["ADM0_A3"]: shape(s.shape.__geo_interface__)
            for s in r.iterShapeRecords() if s.record["ADM0_A3"] in ("DZA", "MAR", "TUN", "ESP")}


IFS = "https://openmeteo.s3.amazonaws.com/data/ecmwf_ifs"
IFS_N = 1280                    # ECMWF O1280 reduced Gaussian grid
IFS_VARS = ["temperature_2m", "dew_point_2m", "wind_u_component_10m",
            "wind_v_component_10m", "precipitation"]
LAPSE = 0.0065                  # K per metre, as Open-Meteo applies it


def gaussian_grid(lat_lo, lat_hi):
    """Latitude, longitude and flat index of every O1280 point in a band."""
    dy = 180 / (2 * IFS_N + 0.5)
    lines = range(int(IFS_N - 1 - lat_hi / dy), int(IFS_N - 1 - lat_lo / dy) + 2)
    width = [20 + 4 * (y if y < IFS_N else 2 * IFS_N - 1 - y) for y in range(2 * IFS_N)]
    start = np.concatenate([[0], np.cumsum(width)])
    lat, lon, idx = [], [], []
    for y in lines:
        x = np.arange(width[y])
        lat.append(np.full(width[y], (IFS_N - y - 1) * dy + dy / 2))
        lon.append(np.where(x * 360 / width[y] >= 180, x * 360 / width[y] - 360, x * 360 / width[y]))
        idx.append(start[y] + x)
    return np.concatenate(lat), np.concatenate(lon), np.concatenate(idx)


def api_points(uni):
    """The grid point and elevation the archive API uses for each cell.

    It picks by terrain, not just distance, so ask it: one day per 150 cells
    costs a few requests of quota instead of weeks.
    """
    path = DATA / "interim" / "ifs_points.parquet"
    if path.exists():
        return pd.read_parquet(path)
    rows = []
    for cells in (uni.iloc[i:i + 150] for i in range(0, len(uni), 150)):
        for attempt in range(6):
            r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=120, params={
                "latitude": ",".join(f"{v:.4f}" for v in cells.lat),
                "longitude": ",".join(f"{v:.4f}" for v in cells.lon),
                "start_date": "2026-07-01", "end_date": "2026-07-01",
                "daily": "temperature_2m_max", "timezone": "Africa/Algiers"})
            if r.status_code != 429:
                break
            time.sleep(65)      # each location counts against a per-minute quota
        r.raise_for_status()
        time.sleep(65)
        rows += [(c, j["latitude"], j["longitude"], j["elevation"])
                 for c, j in zip(cells.cell_id, r.json())]
    out = pd.DataFrame(rows, columns=["cell_id", "point_lat", "point_lon", "elevation"])
    out.to_parquet(path, index=False)
    return out


def weather_from_archive(uni, year=2026):
    """The year's daily weather, rebuilt from the hourly data the API serves.

    For recent years the archive API answers from ECMWF IFS. Checked against
    300 cells x 304 days fetched from the API: wind, rain and mean temperature
    are identical, temp_min is off by 0.1 C and rh_min by 0.1 on average.
    Chunks already fetched from the API are kept.
    """
    from firerisk import weather as wx
    from omfiles import OmFileReader
    chunks = wx.chunk_cells(uni, 150)
    todo = [i for i in range(len(chunks))
            if not (DATA / "raw" / "weather" / str(year) / f"chunk_{i:03d}.parquet").exists()]
    if not todo:
        return
    pts = api_points(uni).set_index("cell_id").loc[uni.cell_id]
    lat, lon, flat = gaussian_grid(pts.point_lat.min() - .2, pts.point_lat.max() + .2)
    pick = np.array([np.argmin(np.hypot(lat - a, lon - b))
                     for a, b in zip(pts.point_lat, pts.point_lon)])
    assert np.hypot(lat[pick] - pts.point_lat, lon[pick] - pts.point_lon).max() < 0.01
    want = np.unique(flat[pick])
    runs = np.split(want, np.flatnonzero(np.diff(want) > 1) + 1)

    first = int(pd.Timestamp(f"{year - 1}-12-31 23:00").timestamp() // 3600)
    days = (pd.Timestamp(f"{year}-10-31") - pd.Timestamp(f"{year}-01-01")).days + 1
    hours = days * 24

    def read(var):
        parts, t = [], first
        while t < first + hours:
            c, off = divmod(t, CHUNK_HOURS)
            n = min(CHUNK_HOURS - off, first + hours - t)
            parts.append((c, off, n))
            t += n

        def one(part):
            c, off, n = part
            with OmFileReader.from_fsspec(Blocks(), f"{IFS}/{var}/chunk_{c}.om") as f:
                return np.concatenate([np.asarray(f[0:1, int(r[0]):int(r[-1]) + 1, off:off + n])[0]
                                       for r in runs])
        with ThreadPoolExecutor(8) as ex:
            return np.concatenate(list(ex.map(one, parts)), axis=1)

    where = np.searchsorted(want, flat[pick])
    hourly = {v: read(v)[where].astype(float) for v in IFS_VARS}
    with OmFileReader.from_fsspec(Blocks(), f"{IFS}/static/HSURF.om") as f:
        model_elev = np.array([np.asarray(f[0:1, int(i):int(i) + 1])[0, 0] for i in flat[pick]])
    shift = ((model_elev - pts.elevation.to_numpy()) * LAPSE)[:, None]
    temp = hourly["temperature_2m"] + shift

    def es(x):
        return np.exp(17.625 * x / (243.04 + x))
    rh = np.clip(100 * es(hourly["dew_point_2m"]) / es(hourly["temperature_2m"]), 0, 100)
    vpd = 0.6108 * np.exp(17.27 * temp / (temp + 237.3)) * (1 - rh / 100)
    wind = np.hypot(hourly["wind_u_component_10m"], hourly["wind_v_component_10m"]) * 3.6

    def daily(x, how):
        return getattr(x.reshape(len(uni), days, 24), how)(axis=2).ravel()
    out = pd.DataFrame({
        "cell_id": np.repeat(uni.cell_id.to_numpy(), days),
        "date": np.tile(pd.date_range(f"{year}-01-01", periods=days), len(uni)),
        "temp_max": daily(temp, "max").round(1), "temp_min": daily(temp, "min").round(1),
        "temp_mean": daily(temp, "mean").round(1),
        "rh_min": daily(rh, "min").round().astype(int), "rh_mean": daily(rh, "mean").round().astype(int),
        "wind_max": daily(wind, "max").round(1), "wind_mean": daily(wind, "mean").round(1),
        "precip_sum": daily(hourly["precipitation"], "sum").round(1),
        "vpd_max": daily(vpd, "max").round(2)})
    for i, cells in enumerate(chunks):
        part = out[out.cell_id.isin(cells.cell_id)].reset_index(drop=True)
        dest = DATA / "raw" / "weather" / str(year) / f"chunk_{i:03d}.parquet"
        if i in todo:
            part.to_parquet(dest, index=False)
        else:
            api = pd.read_parquet(dest)
            err = (part.drop(columns=["cell_id", "date"]) - api.drop(columns=["cell_id", "date"])).abs()
            print(f"  chunk {i} vs API, mean abs error:", err.mean().round(3).to_dict())
    print(f"  wrote {len(todo)} chunks from the archive")


def weather(uni):
    sys.path.insert(0, str(Path(__file__).parent))
    import os
    os.environ.setdefault("FIRMS_MAP_KEY", "not-needed-for-weather")
    import fetch_weather
    from firerisk import weather as wx
    from firerisk.config import load_config
    cfg = replace(load_config(), year_start=2026, year_end=2026)
    chunks = wx.chunk_cells(uni, cfg.weather_chunk_size)
    return fetch_weather.fetch_until_done(cfg, chunks, [(2026, i) for i in range(len(chunks))])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", choices=["soil", "land", "weather", "archive"])
    sys.exit({"soil": soil, "land": land, "weather": weather,
              "archive": weather_from_archive}[ap.parse_args().what](universe()))
