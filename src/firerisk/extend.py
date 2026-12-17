"""Additions on top of the published dataset. Existing rows never change.

Re-running the sampler over 2012-2026 would redraw every negative, because
they are pooled across all years, and could grow the universe. So the new
season is sampled on its own, against the frozen 1,423 cells, and appended.
"""
import numpy as np
import pandas as pd

from .grid import neighbours
from .panel import build_exclusion, season_days

def type_from_history(new, history, decimals=2):
    """Give near-real-time detections the `type` column they arrive without.

    Standard FIRMS files flag static industrial sources (type 2), which
    outnumber vegetation fires here. Near-real-time files do not, so reuse the
    archive: anything within ~1 km of a past non-vegetation source is static.
    shortcut: a source first lit after the archive ends is missed, rebuild from
    the standard files once FIRMS publishes them.
    """
    if "type" in new:
        return new
    static = history[history["type"] != 0]
    known = {
        (round(a + i * 10.0 ** -decimals, decimals), round(b + j * 10.0 ** -decimals, decimals))
        for a, b in zip(static.latitude.round(decimals), static.longitude.round(decimals))
        for i in (-1, 0, 1) for j in (-1, 0, 1)
    }
    here = zip(new.latitude.round(decimals), new.longitude.round(decimals))
    return new.assign(type=[2 if (round(a, decimals), round(b, decimals)) in known else 0
                            for a, b in here])


def yearly_negative_quota(dataset):
    """Negatives each cell has had per season so far, at least one."""
    neg = dataset[dataset.label == 0]
    per_cell = neg.groupby("cell_id").size() / dataset.year.nunique()
    cells = sorted(dataset.cell_id.unique())
    return per_cell.reindex(cells, fill_value=0).round().clip(lower=1).astype(int)


def sample_season_negatives(quota, det_all, year, season, buffer_days, seed):
    """Same guards as panel.sample_negatives, for one season and a fixed quota.

    A per-cell quota rather than 3x this season's positives: in the published
    rows negatives are spread evenly over years while positives are not, so 3x
    would give the new season a base rate unlike every other.
    """
    rng = np.random.default_rng(seed)
    days = season_days([year], *season)
    exclusion = build_exclusion(det_all)
    rows = []
    for cell, n in quota.items():
        free = days[~blocked_days(cell, days, exclusion, buffer_days)]
        for i in rng.choice(len(free), size=min(n, len(free)), replace=False):
            rows.append((cell, free[i]))
    return (pd.DataFrame(rows, columns=["cell_id", "date"])
              .sort_values(["cell_id", "date"]).reset_index(drop=True))


def blocked_days(cell, days, exclusion, buffer_days):
    """Days that cannot be called fire-free: own fire +/- buffer, or a
    neighbour burning that same day."""
    out = np.zeros(len(days), dtype=bool)
    for d in exclusion.get(cell, ()):
        out |= np.abs((days - d).days) <= buffer_days
    near = set().union(*(exclusion.get(nb, set()) for nb in neighbours(cell)))
    return out | days.isin(list(near))


def full_panel(cells, det_all, qual, years, season, buffer_days):
    """Every cell on every season day, at the real base rate, nothing sampled.

    `ambiguous` marks unlabelled days the sampler would have refused to use as
    a negative. Drop them to score cleanly, keep them to score as deployed.
    """
    days = season_days(years, *season)
    exclusion = build_exclusion(det_all)
    out = pd.concat(
        [pd.DataFrame({"cell_id": c, "date": days,
                       "ambiguous": blocked_days(c, days, exclusion, buffer_days)})
         for c in cells], ignore_index=True)
    fires = (qual.groupby(["cell_id", "date"])
                 .agg(n_detections=("date", "size"), max_frp=("frp", "max"))
                 .reset_index())
    out = out.merge(fires, on=["cell_id", "date"], how="left")
    out["n_detections"] = out.n_detections.fillna(0).astype(int)
    out["label"] = (out.n_detections > 0).astype(int)
    out["ambiguous"] &= out.label == 0
    return out


def second_satellite(rows, qual, start):
    """Qualifying detections by another satellite on the same cell and day.

    Kept apart from n_detections: folding it in would make fires jump in the
    year the satellite joined. NaN before `start`, meaning "not watching",
    which is not the same as 0.
    """
    n = qual.groupby(["cell_id", "date"]).size().rename("n")
    out = rows[["cell_id", "date"]].merge(n.reset_index(), on=["cell_id", "date"], how="left")
    out = out["n"].fillna(0).where(out["date"] >= pd.Timestamp(start))
    return pd.Series(out.to_numpy(), index=rows.index)


def append_only(old, new):
    """Append rows, refusing to touch or duplicate a published one."""
    both = pd.concat([old, new], ignore_index=True)
    if both.duplicated(["cell_id", "date"]).any():
        raise ValueError("new rows collide with published (cell_id, date) pairs")
    pd.testing.assert_frame_equal(
        both.iloc[:len(old)][list(old.columns)], old, check_dtype=False)
    return both


def gpkg_geometry(blob):
    """GeoPackage geometry blob -> shapely geometry (skip its header)."""
    import shapely
    flags = blob[3]
    envelope = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(flags >> 1) & 7]
    return shapely.from_wkb(bytes(blob[8 + envelope:]))


def algeba_burned(gpkg, cells, half=0.05):
    """Hectares of each cell burned each year, from the ALGEBA layers."""
    import sqlite3
    import shapely
    from shapely.geometry import box
    boxes = [box(c.lon - half, c.lat - half, c.lon + half, c.lat + half)
             for c in cells.itertuples()]
    tree = shapely.STRtree(boxes)
    # Degrees to hectares at each cell's latitude.
    ha = np.array([111.32 ** 2 * np.cos(np.radians(c.lat)) * 100 for c in cells.itertuples()])
    con = sqlite3.connect(f"file:{gpkg}?mode=ro", uri=True)
    layers = [r[0] for r in con.execute(
        "select table_name from gpkg_contents where data_type = 'features'")]
    rows = []
    for layer in layers:
        year = int(layer[-4:])
        geoms = [gpkg_geometry(g) for (g,) in con.execute(f'select Shape from "{layer}"')]
        burned = np.zeros(len(boxes))
        for poly in geoms:
            for i in tree.query(poly, predicate="intersects"):
                burned[i] += shapely.intersection(poly, boxes[i]).area * ha[i]
        rows += [(cid, year, b) for cid, b in zip(cells.cell_id, burned) if b > 0]
    return pd.DataFrame(rows, columns=["cell_id", "year", "burned_ha"])


def burn_history(rows, burned, cell_ha, window=5):
    """Years since the cell last burned, and the share burned in the last
    `window` years. Only years BEFORE the row's year: the same year's burn
    may be the fire the row is labelled with."""
    years = sorted(set(rows.year))
    by_cell = {c: g.set_index("year").burned_ha for c, g in burned.groupby("cell_id")}
    since, frac = {}, {}
    for cell, area in cell_ha.items():
        hist = by_cell.get(cell, pd.Series(dtype=float))
        for y in years:
            past = hist[hist.index < y]
            since[cell, y] = y - past.index.max() if len(past) else np.nan
            frac[cell, y] = min(past[past.index >= y - window].sum() / area, 1.0)
    keys = list(zip(rows.cell_id, rows.year))
    return (pd.Series([since.get(k, np.nan) for k in keys], index=rows.index),
            pd.Series([frac.get(k, np.nan) for k in keys], index=rows.index))
