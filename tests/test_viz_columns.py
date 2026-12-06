"""Tests for uavrt_sim/viz/core.py: height references, relief, positions, grid comparison."""

import numpy as np
import pytest

from uavrt_sim.io.signal_files import synthetic_volume
from uavrt_sim.viz import core

HEIGHTS = (10.0, 20.0, 40.0, 60.0, 90.0, 120.0)


def _linear_in_amsl(ds, a=-150.0, b=0.25):
    """Replace every tag's power with a + b * (height above sea level)."""
    z = core.level_heights_amsl_m(ds)
    ds["received_power_dbm"].values[:] = (a + b * z)[None].astype(np.float32)
    return ds


def test_column_interp_reproduces_a_linear_column_and_blanks_outside():
    ground = 87.0
    levels = ground + np.array(HEIGHTS)
    values = -150.0 + 0.25 * levels
    inside = np.linspace(levels[0], levels[-1], 57)
    got = np.array([core.column_interp(levels, values, z) for z in inside])
    np.testing.assert_allclose(got, -150.0 + 0.25 * inside, rtol=0, atol=1e-12)
    for z in (levels[0] - 0.01, levels[-1] + 0.01, 0.0, 1e4):
        assert np.isnan(core.column_interp(levels, values, z))


def test_above_sea_level_slice_reproduces_linear_power_within_the_band_only():
    ds = _linear_in_amsl(synthetic_volume(n_east=21, n_north=21))
    ground = ds["ground_amsl_m"].values.astype(float)
    bottom, top = ground + HEIGHTS[0], ground + HEIGHTS[-1]
    checked_inside = checked_outside = 0
    for z in (95.0, 130.0, 175.0, 210.0, 260.0, 330.0):
        s = core.overhead_slice(ds, "amsl", z, tag=0)
        inside = (z >= bottom) & (z <= top)
        # The stored values are float32, so "exactly" means to float32 rounding of the inputs.
        np.testing.assert_allclose(s[inside], -150.0 + 0.25 * z, rtol=0, atol=1e-4)
        assert np.all(np.isnan(s[~inside]))
        checked_inside += inside.sum()
        checked_outside += (~inside).sum()
    assert checked_inside > 500 and checked_outside > 500  # both cases really exercised


def test_above_the_tag_is_above_sea_level_shifted_by_the_tag_height():
    ds = synthetic_volume(n_east=21, n_north=21)
    t = 1
    tag_z = float(ds["tag_ground_amsl_m"].values[t] + ds["tag_height_agl_m"].values[t])
    a = core.overhead_slice(ds, "tag", 50.0, tag=t, reference_tag=t)
    b = core.overhead_slice(ds, "amsl", tag_z + 50.0, tag=t)
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    np.testing.assert_allclose(a[~np.isnan(a)], b[~np.isnan(b)])


def test_stored_levels_come_back_unchanged():
    ds = synthetic_volume(n_east=11, n_north=11)
    s = core.overhead_slice(ds, "agl", 40.0, tag="tag-b")
    np.testing.assert_array_equal(s, ds["received_power_dbm"].values[1, 2].astype(float))
    with pytest.raises(ValueError, match="not a stored level"):
        core.overhead_slice(ds, "agl", 41.0)


def test_strongest_takes_the_largest_finite_value():
    a = np.array([[1.0, np.nan, np.nan], [2.0, 5.0, np.nan]])
    np.testing.assert_array_equal(core.strongest(a)[:2], [2.0, 5.0])
    assert np.isnan(core.strongest(a)[2])


def test_vertical_slice_matches_column_interp_and_has_ground():
    ds = _linear_in_amsl(synthetic_volume(n_east=15, n_north=15))
    dist, z, v, ground = core.vertical_slice(ds, "east", 7, tag=0, n_z=50)
    assert v.shape == (50, 15)
    np.testing.assert_allclose(ground, ds["ground_amsl_m"].values[7])
    zz = np.broadcast_to(z[:, None], v.shape)
    inside = (zz >= ground + HEIGHTS[0]) & (zz <= ground + HEIGHTS[-1])
    np.testing.assert_allclose(v[inside], -150.0 + 0.25 * zz[inside], atol=1e-4)
    assert np.all(np.isnan(v[~inside]))


def test_hillshade_of_flat_ground_is_the_sine_of_the_sun_altitude():
    e = np.arange(10) * 30.0
    hs = core.hillshade(np.full((10, 10), 123.0), e, e, altitude_deg=40.0)
    np.testing.assert_allclose(hs, np.sin(np.radians(40.0)))


def test_hillshade_lights_slopes_facing_the_sun():
    e = np.arange(20) * 10.0
    E, N = np.meshgrid(e, e)
    facing_east = core.hillshade(-0.5 * E, e, e)  # ground falls toward the east, so it faces east
    facing_west = core.hillshade(0.5 * E, e, e)
    assert facing_west.mean() > facing_east.mean()  # light from the north-west by default
    # Exact value for the plane z = -0.5 x lit from azimuth 315, altitude 45: n . s.
    n = np.array([0.5, 0, 1]) / np.sqrt(1.25)
    s = np.array([np.cos(np.radians(45)) * np.sin(np.radians(315)), np.cos(np.radians(45)) * np.cos(np.radians(315)), np.sin(np.radians(45))])
    np.testing.assert_allclose(facing_east[5:-5, 5:-5], n @ s)


def test_lat_lon_fit_returns_the_grid_positions():
    ds = synthetic_volume()
    f = core.LatLonToGrid.fit(ds)
    assert f.max_residual_m < 0.01
    e, n = f(ds["tag_lat_deg"].values, ds["tag_lon_deg"].values)
    np.testing.assert_allclose(e, ds["tag_east_m"].values, atol=0.01)
    np.testing.assert_allclose(n, ds["tag_north_m"].values, atol=0.01)


def test_same_grid_check():
    a = synthetic_volume(n_east=21, n_north=21)
    b = a.copy(deep=True)
    b["ground_amsl_m"].values[:] += 3.0  # a different elevation model is allowed
    core.check_same_grid(a, b)
    with pytest.raises(core.GridMismatchError, match="east_m"):
        core.check_same_grid(a, synthetic_volume(n_east=23, n_north=21))
    with pytest.raises(core.GridMismatchError, match="height_agl_m"):
        core.check_same_grid(a, synthetic_volume(n_east=21, n_north=21, heights_m=(10, 30)))
    c = a.copy(deep=True)
    c = c.assign_coords(east_m=("east", a["east_m"].values + 5.0, a["east_m"].attrs))
    with pytest.raises(core.GridMismatchError, match="largest difference 5"):
        core.check_same_grid(a, c)


def test_color_ranges():
    assert core.power_range_dbm(np.array([-123.0, -101.0, np.nan])) == (-125.0, -100.0)
    assert core.difference_range_db(np.array([0.2, -0.1])) == 1.0
