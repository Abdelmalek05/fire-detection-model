"""Extend the published dataset: 2026 season, extra columns, full daily panel.

    python scripts/extend_dataset.py firms    # 2026 + NOAA-20 detections (needs key)
    python scripts/extend_dataset.py build    # data/processed/dataset.parquet
    python scripts/extend_dataset.py panel    # data/processed/panel_full.parquet

Reads data/published/dataset.parquet (Kaggle v3) and never alters its rows.
Run scripts/fetch_extras.py first. Place the published file there yourself.
"""
import argparse
import io
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from firerisk import extend, features, firms, ndvi as ndvi_mod
from firerisk.build import _load_cached_weather, _write_dataset
from firerisk.config import load_config

DATA = Path("data")
NEW_YEAR = 2026
AVAILABILITY = "https://firms.modaps.eosdis.nasa.gov/api/data_availability/csv/{}/ALL"
LAND = ["country", "lc_tree", "lc_shrub", "lc_grass", "lc_crop", "lc_built", "lc_bare", "lc_water"]


def season_cfg(cfg, source, first, last):
    """Same config, other satellite or years, cached in its own folder."""
    return replace(cfg, firms_source=source, year_start=first, year_end=last,
                   data_dir=DATA / "firms_extra" / source)


def availability(cfg):
    r = requests.get(AVAILABILITY.format(cfg.map_key), timeout=60)
    r.raise_for_status()
    t = pd.read_csv(io.StringIO(r.text))
    if "data_id" not in t:
        raise SystemExit(f"FIRMS did not accept the key: {r.text[:200]}")
    return t.set_index("data_id")


def sources(cfg):
    """[(source, first year, last year)] and the first NOAA-20 season.

    FIRMS moves detections from near-real-time to standard files month by
    month, and a date lives in one of the two. So the new season is read from
    both. Delete data/firms_extra to pick up months promoted since the fetch.
    """
    have = availability(cfg)
    covered = have.max_date.max()
    if covered < f"{NEW_YEAR}-{cfg.season_end}":
        raise SystemExit(f"FIRMS stops at {covered}, the {NEW_YEAR} season is incomplete")
    plan, start = [], None
    for sat in ("SNPP", "NOAA20"):
        sp, nrt = have.loc[f"VIIRS_{sat}_SP"], have.loc[f"VIIRS_{sat}_NRT"]
        gap = (pd.Timestamp(nrt.min_date) - pd.Timestamp(sp.max_date)).days
        if sp.max_date < f"{NEW_YEAR}-{cfg.season_end}" and gap > 1:
            raise SystemExit(f"{sat}: {gap - 1} days between standard and near-real-time files")
        first = int(sp.min_date[:4]) + (sp.min_date[5:] > cfg.season_start)
        plan += [(f"VIIRS_{sat}_SP", first, NEW_YEAR), (f"VIIRS_{sat}_NRT", NEW_YEAR, NEW_YEAR)]
        start = f"{first}-{cfg.season_start}"
    return plan, start


def fetch(cfg):
    plan, start = sources(cfg)
    for source, a, b in plan:
        print(f"{source} {a}-{b}", flush=True)
        c = season_cfg(cfg, source, a, b)
        firms.fetch_all(c)
        check_files(c)
    pd.DataFrame(plan, columns=["source", "first", "last"]).assign(noaa20_start=start).to_csv(
        DATA / "firms_extra" / "plan.csv", index=False)


def check_files(c):
    """FIRMS reports errors as text with status 200, which would be cached as
    an empty season. Remove those and stop."""
    for year in c.years:
        files = list((c.data_dir / "raw" / "firms" / str(year)).glob("*.csv"))
        bad = [f for f in files if not f.read_text().startswith("latitude,")]
        for f in bad:
            print(f"  bad response {f}: {f.read_text()[:120]!r}")
            f.unlink()
        if bad:
            raise SystemExit("FIRMS returned errors instead of data, rerun to retry")


def raw(cfg, source, a, b):
    c = season_cfg(cfg, source, a, b)
    files = [f for y in c.years for f in sorted((c.data_dir / "raw" / "firms" / str(y)).glob("*.csv"))]
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def detections(cfg):
    """({satellite: cleaned detections}, NOAA-20 start date)."""
    plan = pd.read_csv(DATA / "firms_extra" / "plan.csv")
    history = raw(cfg, "VIIRS_SNPP_SP", cfg.year_start, cfg.year_end)
    out = {"snpp": [], "noaa20": []}
    for p in plan.itertuples():
        d = extend.type_from_history(raw(cfg, p.source, p.first, p.last), history)
        out["noaa20" if "NOAA20" in p.source else "snpp"].append(d)
    return ({k: firms.clean(pd.concat(v, ignore_index=True), cfg) for k, v in out.items()},
            plan.noaa20_start[0])


def algerian_cells():
    """The published universe is a bounding box, so ~11% of it is Tunisia,
    Morocco and Spain. Published rows stay, new rows are Algeria only."""
    uni = pd.read_parquet(DATA / "interim" / "universe.parquet")
    land = pd.read_parquet(DATA / "interim" / "land.parquet")
    return uni[uni.cell_id.isin(land.cell_id[land.country == "DZA"])].reset_index(drop=True)


def weather_features(cfg, uni, years):
    wx = _load_cached_weather(cfg, uni)
    return wx[wx.date.dt.year.isin(years)].reset_index(drop=True)


def add_vegetation(rows):
    raw_dir = DATA / "raw" / "ndvi"
    parts = [pd.read_parquet(DATA / "interim" / "ndvi.parquet")]
    if (raw_dir / f"ndvi_{NEW_YEAR}.csv").exists():
        new = ndvi_mod.consolidate(raw_dir)
        parts.append(new[new.composite_start.dt.year == NEW_YEAR])
    veg = pd.concat(parts, ignore_index=True).drop_duplicates(["cell_id", "composite_start"])
    # pandas 3 keeps whatever date precision each file had, merge_asof needs one.
    veg[["composite_start", "composite_end"]] = veg[["composite_start", "composite_end"]].astype("datetime64[ns]")
    rows = rows.assign(date=rows.date.astype("datetime64[ns]"))
    out = ndvi_mod.attach(rows, ndvi_mod.with_anomalies(veg, ndvi_mod.climatology(veg)))
    if veg.composite_start.dt.year.max() < NEW_YEAR:
        # A Dec composite is 150+ days stale by June: blank it rather than pass it off as current.
        late = out.date.dt.year == NEW_YEAR
        out.loc[late, ndvi_mod.NDVI_JOIN_COLS] = np.nan
        print(f"no {NEW_YEAR} NDVI, its vegetation columns are empty. Fill them with "
              f"scripts/fetch_ndvi.py --from-year {NEW_YEAR} --to-year {NEW_YEAR}")
    return out


def add_columns(rows, det, cfg, noaa_start):
    n = len(rows)
    rows = rows.merge(pd.read_parquet(DATA / "interim" / "soil_moisture.parquet"),
                      on=["cell_id", "date"], how="left")
    rows = rows.merge(pd.read_parquet(DATA / "interim" / "land.parquet")[["cell_id", *LAND]],
                      on="cell_id", how="left")
    rows["n_detections_noaa20"] = extend.second_satellite(
        rows, firms.qualifying(det["noaa20"], cfg), noaa_start)
    rows["algeba_years_since_burn"], rows["algeba_burned_frac_5y"] = algeba(rows)
    assert len(rows) == n
    return rows


def algeba(rows):
    """Burn history from ALGEBA (Landsat, 1984-2025), if the file is there."""
    gpkg = DATA / "raw" / "ALGEBA_1984_2025_v1.0.gpkg"
    cache = DATA / "interim" / "algeba_burned.parquet"
    if not gpkg.exists():
        print(f"no {gpkg}, skipping the ALGEBA columns")
        return np.nan, np.nan
    uni = pd.read_parquet(DATA / "interim" / "universe.parquet")
    if not cache.exists():
        extend.algeba_burned(gpkg, uni).to_parquet(cache, index=False)
    cell_ha = {c.cell_id: 111.32 ** 2 * np.cos(np.radians(c.lat)) for c in uni.itertuples()}
    return extend.burn_history(rows, pd.read_parquet(cache), cell_ha)


def build(cfg):
    old = pd.read_parquet(DATA / "published" / "dataset.parquet")
    uni = algerian_cells()
    det, noaa_start = detections(cfg)
    snpp, qual = det["snpp"], firms.qualifying(det["snpp"], cfg)
    check_labels(old, qual)

    season = (cfg.season_start, cfg.season_end)
    this = qual[(qual.year == NEW_YEAR) & (qual.date <= f"{NEW_YEAR}-{cfg.season_end}")]
    from firerisk.panel import build_positives
    pos = build_positives(this, uni, cfg.max_positives_per_cell_season)
    neg = extend.sample_season_negatives(extend.yearly_negative_quota(old[old.cell_id.isin(uni.cell_id)]), snpp, NEW_YEAR,
                                         season, cfg.temporal_buffer_days, cfg.random_seed)
    rows = pd.concat([pos.assign(label=1, sample_kind="positive"),
                      neg.assign(label=0, sample_kind="matched_negative", n_detections=0,
                                 max_frp=np.nan)], ignore_index=True)
    wx = features.add_rolling(weather_features(cfg, uni, [NEW_YEAR]))
    new = add_vegetation(features.assemble(rows, wx, uni, cfg, qual))
    new["split"] = f"test_{NEW_YEAR}"

    out = add_columns(extend.append_only(old, new[old.columns]), det, cfg, noaa_start)
    out = out.sort_values(["cell_id", "date"]).reset_index(drop=True)
    (DATA / "processed").mkdir(exist_ok=True)
    _write_dataset(out, DATA / "processed" / "dataset.parquet", cfg.temporal_buffer_days)
    out.to_csv(DATA / "processed" / "dataset.csv", index=False)
    print(out.groupby(["split", "label"]).size().to_string())
    print(out.isna().mean()[lambda s: s > 0].round(4).to_string())
    seen = out[(out.label == 0) & out.n_detections_noaa20.notna()]
    print(f"label 0 rows where NOAA-20 did see fire: {(seen.n_detections_noaa20 > 0).mean():.2%}")


def check_labels(old, qual):
    """The published positives must be reproduced by the detections in hand."""
    have = set(zip(qual.cell_id, qual.date))
    pos = old[old.label == 1]
    hit = np.mean([k in have for k in zip(pos.cell_id, pos.date)])
    print(f"published positives found again in FIRMS: {hit:.2%}")
    if hit < 0.99:
        raise SystemExit("detections do not match the published labels, refusing to extend")


def panel(cfg):
    uni = algerian_cells()
    det, noaa_start = detections(cfg)
    qual = firms.qualifying(det["snpp"], cfg)
    years = range(cfg.year_start, NEW_YEAR + 1)
    rows = extend.full_panel(uni.cell_id, det["snpp"], qual, years,
                             (cfg.season_start, cfg.season_end), cfg.temporal_buffer_days)
    flags = rows[["cell_id", "date", "ambiguous"]]
    wx = features.add_rolling(weather_features(cfg, uni, years))
    out = features.assemble(rows.assign(sample_kind="full"), wx, uni, cfg, qual)
    out.loc[out.year == NEW_YEAR, "split"] = f"test_{NEW_YEAR}"
    out = add_columns(add_vegetation(out), det, cfg, noaa_start).merge(
        flags, on=["cell_id", "date"], how="left").drop(columns="sample_kind")
    floats = out.select_dtypes("float64").columns
    out[floats] = out[floats].astype("float32")
    _write_dataset(out, DATA / "processed" / "panel_full.parquet", cfg.temporal_buffer_days)
    print(f"{len(out):,} of {len(rows):,} cell-days have weather, "
          f"fire rate {out.label.mean():.3%}, ambiguous {out.ambiguous.mean():.2%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["firms", "build", "panel"])
    stage = ap.parse_args().stage
    sys.exit({"firms": fetch, "build": build, "panel": panel}[stage](load_config()))
