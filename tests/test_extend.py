import numpy as np
import pandas as pd
import pytest

from firerisk import extend

SEASON = ("06-01", "10-31")


def det(*rows):
    d = pd.DataFrame(rows, columns=["cell_id", "date", "frp"])
    d["date"] = pd.to_datetime(d["date"])
    return d


def test_negatives_respect_buffer_neighbours_and_quota():
    fires = det(("360_40", "2026-07-10", 5.0), ("361_40", "2026-08-01", 5.0))
    quota = pd.Series({"360_40": 500, "300_10": 4})
    neg = extend.sample_season_negatives(quota, fires, 2026, SEASON, 3, 42)
    own = set(neg[neg.cell_id == "360_40"].date)
    assert len(own) == 153 - 7 - 1          # +/-3 days, and the neighbour's day
    assert pd.Timestamp("2026-07-07") not in own
    assert pd.Timestamp("2026-08-01") not in own
    assert (neg.cell_id == "300_10").sum() == 4
    assert not neg.duplicated().any()


def test_full_panel_keeps_every_day_and_real_labels():
    fires = det(("360_40", "2025-07-10", 5.0), ("360_40", "2025-07-10", 9.0))
    p = extend.full_panel(["360_40", "361_40"], fires, fires, [2025], SEASON, 3)
    assert len(p) == 2 * 153
    hit = p[p.label == 1]
    assert len(hit) == 1 and hit.n_detections.item() == 2 and hit.max_frp.item() == 9.0
    assert not hit.ambiguous.item()
    assert p[p.cell_id == "360_40"].ambiguous.sum() == 6
    assert p[p.cell_id == "361_40"].ambiguous.sum() == 1


def test_second_satellite_distinguishes_absent_from_zero():
    rows = det(("a", "2019-07-01", 0), ("a", "2021-07-01", 0), ("a", "2021-07-02", 0))
    rows.index = [7, 8, 9]
    got = extend.second_satellite(rows, det(("a", "2021-07-02", 3.0)), "2020-01-01")
    assert np.isnan(got[7]) and got[8] == 0 and got[9] == 1


def test_nrt_detections_near_a_static_source_are_dropped():
    hist = pd.DataFrame({"latitude": [36.001], "longitude": [5.001], "type": [2]})
    new = pd.DataFrame({"latitude": [36.008, 36.5], "longitude": [4.996, 5.0]})
    assert extend.type_from_history(new, hist)["type"].tolist() == [2, 0]


def test_append_refuses_a_published_pair():
    old = det(("a", "2025-07-01", 1.0))
    assert len(extend.append_only(old, det(("a", "2026-07-01", 1.0)))) == 2
    with pytest.raises(ValueError, match="collide"):
        extend.append_only(old, old)


def test_burn_history_only_looks_at_earlier_years():
    rows = pd.DataFrame({"cell_id": ["a", "a", "a", "b"], "year": [2012, 2015, 2020, 2015]})
    burned = pd.DataFrame({"cell_id": ["a", "a"], "year": [2010, 2015], "burned_ha": [50.0, 30.0]})
    since, frac = extend.burn_history(rows, burned, {"a": 100.0, "b": 100.0})
    assert since.tolist()[:3] == [2, 5, 5] and np.isnan(since[3])
    assert frac.tolist() == [0.5, 0.5, 0.3, 0.0]
