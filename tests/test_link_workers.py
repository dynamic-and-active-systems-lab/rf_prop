"""Tests for received_power_batch's workers argument (docs/INTERFACES.md section 14, "Worker
processes"; written by the coordinator, 2026-12-16).

The promise is that workers changes only how long the call takes: the valid, at_floor and
far_in_validity_range masks and the errors are exactly the same as with workers=None, and every
number agrees to within section 14's 1e-6. Splitting the transmitter positions into chunks changes
the length of the arrays the geometry is computed on, which can move the last digit (about 1e-13 here:
look_angles on a one-element array differs from the same element in a longer one). Each check runs
the same call both ways; numbers are compared to TOL_WORKERS, far tighter than the contract's. The sites and links are
test_link_batch.py's synthetic ones. Starting worker processes takes a second or two, so each test
builds few Links.
"""

from dataclasses import fields

import numpy as np
import pytest

pytest.importorskip("rasterio")

from rf_prop import link, terrain  # noqa: E402
from test_link_batch import CONFIGS, LEVEL, enu_points, hole_case, make_link, make_site  # noqa: E402
from rf_prop.types import Attitude  # noqa: E402


TOL_WORKERS = 1e-9  # in each field's own unit; the contract allows 1e-6


def assert_same(a: link.BatchResult, b: link.BatchResult) -> None:
    for f in fields(link.BatchResult):
        x, y = getattr(a, f.name), getattr(b, f.name)
        assert x.dtype == y.dtype and x.shape == y.shape, f.name
        if x.dtype.kind != "f":
            assert np.array_equal(x, y), f.name
            continue
        assert np.array_equal(np.isnan(x), np.isnan(y)) and np.array_equal(np.isinf(x), np.isinf(y)), f.name
        finite = np.isfinite(x)
        assert np.array_equal(x[~finite & ~np.isnan(x)], y[~finite & ~np.isnan(y)]), f.name  # same infinities
        if finite.any():
            assert np.max(np.abs(x[finite] - y[finite])) <= TOL_WORKERS, f.name


def sample(lk, n=37, seed=0):
    """n transmitter positions from 0 to 900 m out (near, blend and far) and three platforms."""
    r = np.random.default_rng(seed)
    dist = np.concatenate([[0.0], r.uniform(0.3, 900.0, n - 1)])
    az = r.uniform(0.0, 2 * np.pi, n)
    lat, lon = enu_points(dist * np.sin(az), dist * np.cos(az))
    p_lat, p_lon = enu_points([0.0, 60.0, -40.0], [0.0, -30.0, 80.0])
    p_amsl = lk.dem.elevation_amsl_m(p_lat, p_lon) + np.array([60.0, 120.0, 30.0]) + lk._antenna_drop_m
    return lat, lon, p_lat, p_lon, p_amsl


@pytest.mark.parametrize("name", [
    "sloped, body-fixed dipole, attitudes, transmitter at 1.5 m",
    "path clutter on a surface model",
    "path clutter on bare earth, transmitter at 0.5 m",
])
def test_workers_give_the_same_numbers(tmp_path, name):
    cfg = CONFIGS[name]
    lk, tx = make_link(make_site(tmp_path, **cfg["site"]), **cfg["link"])
    lat, lon, p_lat, p_lon, p_amsl = sample(lk)
    att = [Attitude(5.0, -3.0, 40.0), LEVEL, Attitude(-12.0, 8.0, 200.0)] if cfg.get("attitudes") else None
    with lk:
        one = lk.received_power_batch(tx, lat, lon, p_lat, p_lon, p_amsl, att)
        many = lk.received_power_batch(tx, lat, lon, p_lat, p_lon, p_amsl, att, workers=3)
        assert_same(one, many)
        w = one.blend_weight
        assert (w == 0).any() and ((w > 0) & (w < 1)).any() and (w == 1).any(), "sample must cover near, blend and far"
        # The null floor, applied in the workers, too.
        assert_same(lk.received_power_batch(tx, lat, lon, p_lat, p_lon, p_amsl, att, null_floor_dbm=-110.0),
                    lk.received_power_batch(tx, lat, lon, p_lat, p_lon, p_amsl, att, null_floor_dbm=-110.0, workers=3))


def test_pool_is_kept_replaced_and_closed(tmp_path):
    lk, tx = make_link(make_site(tmp_path))
    lat, lon, p_lat, p_lon, p_amsl = sample(lk, n=6)
    lk.received_power_batch(tx, lat, lon, p_lat, p_lon, p_amsl, workers=1)
    lk.received_power_batch(tx, lat[:1], lon[:1], p_lat, p_lon, p_amsl, workers=2)  # one position: no pool needed
    assert lk._pool is None
    lk.received_power_batch(tx, lat, lon, p_lat, p_lon, p_amsl, workers=2)
    first = lk._pool
    lk.received_power_batch(tx, lat, lon, p_lat, p_lon, p_amsl, workers=2)
    assert lk._pool is first  # reused
    lk.received_power_batch(tx, lat, lon, p_lat, p_lon, p_amsl, workers=3)
    assert lk._pool is not first and lk._pool_workers == 3  # replaced
    lk.close()
    assert lk._pool is None
    lk.close()  # twice is harmless
    lk.received_power_batch(tx, lat, lon, p_lat, p_lon, p_amsl)  # the Link still works after close
    with lk:
        lk.received_power_batch(tx, lat, lon, p_lat, p_lon, p_amsl, workers=2)
        assert lk._pool is not None
    assert lk._pool is None


def test_errors_are_the_same(tmp_path):
    lk, tx, lat, lon, p_lat, p_lon, p_amsl = hole_case(tmp_path)
    with lk:
        cases = [(lat, lon), (lat[[0, 1, 3]], lon[[0, 1, 3]]), (lat[[3, 1, 0, 1]], lon[[3, 1, 0, 1]])]
        for la, lo in cases:  # a transmitter in the hole; paths through the hole; repeated positions
            with pytest.raises(terrain.OutsideTerrainError) as one:
                lk.received_power_batch(tx, la, lo, p_lat, p_lon, p_amsl)
            with pytest.raises(terrain.OutsideTerrainError) as many:
                lk.received_power_batch(tx, la, lo, p_lat, p_lon, p_amsl, workers=2)
            assert str(many.value) == str(one.value)
        assert_same(lk.received_power_batch(tx, lat, lon, p_lat, p_lon, p_amsl, outside="mask"),
                    lk.received_power_batch(tx, lat, lon, p_lat, p_lon, p_amsl, outside="mask", workers=2))


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "2"])
def test_bad_workers(tmp_path, bad):
    lk, tx = make_link(make_site(tmp_path))
    lat, lon, p_lat, p_lon, p_amsl = sample(lk, n=3)
    with pytest.raises(ValueError, match="workers"):
        lk.received_power_batch(tx, lat, lon, p_lat, p_lon, p_amsl, workers=bad)
