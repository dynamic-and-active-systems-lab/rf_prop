"""Tests for Link.received_power_batch, the null floor and OutsideTerrainError (task rp1-2;
docs/INTERFACES.md section 14).

The main check, test_batch_matches_received_power, compares every field of the batch with
Link.received_power pair by pair: 6 configurations of 40 transmitter positions by 3 or 4 platform
positions, 880 pairs in all. Between them they cover the near model alone, the blend and the far
model alone; the isotropic antenna and the half-wave dipole, hanging and fixed to the body under
different attitudes; level and sloping, undulating ground; path clutter on and off, on a surface
model and on bare earth; a transmitter under a cover; transmitters below and above 1 m; a platform
less than 1 m above the ground (where the far model is skipped); and a platform straight above a
transmitter. The tolerance is section 14's, 1e-6 in each field's own unit (dB for the losses).

Sites are synthetic GeoTIFFs written to pytest's temporary folder, like those of tests/test_link.py.
"""

import math
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

from rf_prop import geometry, link, terrain  # noqa: E402
from rf_prop.scenario import (  # noqa: E402
    AntennaSpec,
    Bounds,
    CoverSpec,
    ElevationSource,
    PropagationSpec,
    ReceiverSpec,
    ScenarioSpec,
    SiteSpec,
    TransmitterSpec,
)
from rf_prop.types import Attitude, ClutterSpec, GeoPoint  # noqa: E402

LAT0, LON0 = 54.43, -2.96
ORIGIN = GeoPoint(LAT0, LON0, 0.0)
F_HZ = 173.3e6
LEVEL = Attitude(0.0, 0.0, 0.0)
TOL = 1e-6  # docs/INTERFACES.md section 14: element (i, j) within 1e-6 dB of received_power
M_PER_DEG_LON = 111_320.0 * math.cos(math.radians(LAT0))


def make_site(folder: Path, slope_east=0.0, bump_m=0.0, surface="bare_earth", clutter=None, hole_east_m=None) -> SiteSpec:
    """A synthetic site around (LAT0, LON0) on a 1 arc-second grid: 100 m up, rising eastward by
    slope_east, with a north-south undulation of amplitude bump_m. hole_east_m=(a, b): no data
    between a and b meters east of the reference, as a gap in lidar coverage."""
    d = 1.0 / 3600.0
    n = 1200
    west, north = LON0 - 0.15, LAT0 + 0.15
    lon = west + (np.arange(n) + 0.5) * d
    lat = north - (np.arange(n) + 0.5) * d
    east_m = (lon - LON0) * M_PER_DEG_LON
    north_m = (lat - LAT0) * 111_320.0
    values = 100.0 + slope_east * east_m[None, :] + bump_m * np.sin(north_m[:, None] / 150.0)
    if hole_east_m is not None:
        values[:, (east_m > hole_east_m[0]) & (east_m < hole_east_m[1])] = np.nan
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "dem.tif"
    with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(west, north, d, d), nodata=np.nan) as dst:
        dst.write(values.astype("float32"), 1)
    return SiteSpec(
        name="synthetic", folder=folder, reference=GeoPoint(LAT0, LON0),
        bounds=Bounds(LAT0 - 0.1, LAT0 + 0.1, LON0 - 0.1, LON0 + 0.1),
        elevation_sources=(ElevationSource("dem", "file", path, "egm2008", surface),),
        default_elevation=("dem",), ground_type="medium_dry_ground", ground=None, clutter=clutter,
    )


def make_link(site, pattern="isotropic", mount="hanging", drop_m=0.0, tag_h=0.05, pol="vertical",
              path_clutter=False, cover=None):
    tx = TransmitterSpec(id="t", position=GeoPoint(LAT0, LON0), height_agl_m=tag_h, frequency_hz=F_HZ,
                         eirp_dbm=-20.0, polarization=pol, polarization_loss_max_db=3.0, cover=cover)
    rx = ReceiverSpec("generic", -160.0, 1.5, AntennaSpec(pattern, mount, drop_m))
    sc = ScenarioSpec(name="t", path=Path("t.yaml"), seed=1, site=site, transmitters=(tx,), receiver=rx,
                      propagation=PropagationSpec(blend_start_m=250.0, blend_end_m=500.0, path_clutter=path_clutter))
    return link.Link(sc), tx


def enu_points(east_m, north_m):
    lat, lon, _ = geometry.enu_to_geodetic(np.asarray(east_m, float), np.asarray(north_m, float),
                                           np.zeros(np.shape(east_m)), ORIGIN)
    return np.atleast_1d(lat), np.atleast_1d(lon)


def at(tx: TransmitterSpec, lat, lon) -> TransmitterSpec:
    return replace(tx, position=GeoPoint(float(lat), float(lon)))


def compare_pair(res: link.LinkResult, b: link.BatchResult, i: int, j: int) -> dict:
    """Largest difference per field between received_power's result and the batch's element (i, j)."""
    diffs = {}
    for f in fields(link.BatchResult):
        if f.name in ("valid", "at_floor"):
            continue
        x = getattr(res, f.name)
        y = getattr(b, f.name)[i, j]
        if f.name == "far_in_validity_range":
            assert bool(x) == bool(y), (f.name, i, j, x, y)
            continue
        if f.name == "azimuth_rx_to_tx_deg" and res.ground_distance_m < 1e-6:
            continue  # straight above: the direction has no horizontal part, so its azimuth is rounding noise
        if math.isnan(x) or np.isnan(y):
            assert math.isnan(x) and np.isnan(y), (f.name, i, j, x, y)
            continue
        if math.isinf(x) or np.isinf(y):
            assert x == y, (f.name, i, j, x, y)
            continue
        diffs[f.name] = max(diffs.get(f.name, 0.0), abs(float(x) - float(y)))
    return diffs


CONFIGS = {
    "flat, isotropic, transmitter at 5 cm": dict(site={}, link={}),
    "sloped, hanging dipole, horizontal": dict(
        site=dict(slope_east=0.15, bump_m=6.0), link=dict(pattern="half_wave_dipole", drop_m=4.6, pol="horizontal")),
    "sloped, body-fixed dipole, attitudes, transmitter at 1.5 m": dict(
        site=dict(slope_east=0.08, bump_m=10.0),
        link=dict(pattern="half_wave_dipole", mount="body_fixed", tag_h=1.5), attitudes=True),
    "path clutter on a surface model": dict(
        site=dict(slope_east=0.1, bump_m=4.0, surface="surface", clutter=ClutterSpec("forest", 15.0)),
        link=dict(pattern="half_wave_dipole", path_clutter=True)),
    "path clutter on bare earth, transmitter at 0.5 m": dict(
        site=dict(slope_east=-0.05, bump_m=8.0, clutter=ClutterSpec("forest", 15.0)),
        link=dict(path_clutter=True, tag_h=0.5)),
    "under a cover, dipole": dict(
        site=dict(bump_m=3.0),
        link=dict(pattern="half_wave_dipole", drop_m=2.0, tag_h=0.3, cover=CoverSpec(canopy_height_m=8.0, extent_m=30.0))),
}


@pytest.mark.parametrize("name", list(CONFIGS))
def test_batch_matches_received_power(tmp_path, name):
    cfg = CONFIGS[name]
    lk, tx = make_link(make_site(tmp_path, **cfg["site"]), **cfg["link"])
    r = np.random.default_rng(list(CONFIGS).index(name))  # fixed per configuration
    n = 40
    # Distances from 0 to 900 m around the reference: near (< 250 m), blend and far (> 500 m).
    dist = np.concatenate([[0.0], r.uniform(0.3, 250.0, 13), r.uniform(250.0, 500.0, 13), r.uniform(500.0, 900.0, 13)])
    az = r.uniform(0.0, 2 * np.pi, n)
    tx_lat, tx_lon = enu_points(dist * np.sin(az), dist * np.cos(az))
    # Platforms: straight above the reference (so above transmitter 0), and others nearby at 30 to 120 m
    # above the ground; one only 0.5 m above the ground, where the far model is skipped.
    pe, pn = np.array([0.0, 60.0, -40.0, 25.0]), np.array([0.0, -30.0, 80.0, 10.0])
    p_lat, p_lon = enu_points(pe, pn)
    agl = np.array([60.0, 120.0, 30.0, 0.5])
    m = 4 if cfg["link"].get("drop_m", 0.0) == 0.0 else 3  # with an antenna drop a 0.5 m platform would be underground
    p_lat, p_lon, agl = p_lat[:m], p_lon[:m], agl[:m]
    p_amsl = lk.dem.elevation_amsl_m(p_lat, p_lon) + agl + lk._antenna_drop_m
    if cfg.get("attitudes"):
        attitudes = [Attitude(5.0, -3.0, 40.0), LEVEL, Attitude(-12.0, 8.0, 200.0), LEVEL][:m]
    else:
        attitudes = [LEVEL] * m

    b = lk.received_power_batch(tx, tx_lat, tx_lon, p_lat, p_lon, p_amsl, attitudes if cfg.get("attitudes") else None)

    assert b.received_power_dbm.shape == (n, m)
    assert b.valid.all() and not b.at_floor.any()
    w = b.blend_weight
    assert (w == 0).any() and ((w > 0) & (w < 1)).any() and (w == 1).any(), "sample must cover near, blend and far"
    worst: dict = {}
    for i in range(n):
        for j in range(m):
            res = lk.received_power(at(tx, tx_lat[i], tx_lon[i]), GeoPoint(float(p_lat[j]), float(p_lon[j]), float(p_amsl[j])),
                                    attitudes[j])
            for k, v in compare_pair(res, b, i, j).items():
                worst[k] = max(worst.get(k, 0.0), v)
    assert max(worst.values()) <= TOL, worst


def test_far_model_skipped_and_straight_overhead_cases_are_in_the_sample(tmp_path):
    """The comparison above meets the two special cases it claims to: the far model skipped for a
    platform less than 1 m above the ground, and -inf straight above under a dipole."""
    lk, tx = make_link(make_site(tmp_path), pattern="half_wave_dipole")
    lat, lon = enu_points([0.0, 700.0], [0.0, 0.0])
    p_lat, p_lon = enu_points([0.0, 0.0], [0.0, 0.0])
    b = lk.received_power_batch(tx, lat, lon, p_lat, p_lon, np.array([160.0, 100.5]))
    assert b.received_power_dbm[0, 0] == -math.inf  # straight above, dipole hanging: its null (rule 8)
    assert b.blend_weight[1, 1] == 0.0 and np.isnan(b.far_loss_db[1, 1])  # 700 m out, 0.5 m up: far skipped
    assert b.blend_weight[1, 0] == 1.0 and np.isfinite(b.far_loss_db[1, 0])


def test_attitude_forms_agree(tmp_path):
    lk, tx = make_link(make_site(tmp_path, slope_east=0.05), pattern="half_wave_dipole", mount="body_fixed")
    lat, lon = enu_points([100.0, 300.0, 600.0], [50.0, -200.0, 100.0])
    p_lat, p_lon = enu_points([0.0, 20.0], [0.0, 10.0])
    p_amsl = np.array([170.0, 150.0])
    base = lk.received_power_batch(tx, lat, lon, p_lat, p_lon, p_amsl)
    for att in (LEVEL, [LEVEL, LEVEL], (Attitude(0.0, 0.0, 0.0), Attitude(0.0, 0.0, 0.0))):
        other = lk.received_power_batch(tx, lat, lon, p_lat, p_lon, p_amsl, att)
        np.testing.assert_array_equal(other.received_power_dbm, base.received_power_dbm)
    tilted = lk.received_power_batch(tx, lat, lon, p_lat, p_lon, p_amsl, [Attitude(20.0, 0.0, 0.0), LEVEL])
    assert not np.array_equal(tilted.received_power_dbm[:, 0], base.received_power_dbm[:, 0])
    np.testing.assert_array_equal(tilted.received_power_dbm[:, 1], base.received_power_dbm[:, 1])


def test_result_types(tmp_path):
    lk, tx = make_link(make_site(tmp_path))
    lat, lon = enu_points([100.0, 700.0], [0.0, 0.0])
    b = lk.received_power_batch(tx, lat, lon, [LAT0], [LON0], [160.0])
    for f in fields(link.BatchResult):
        a = getattr(b, f.name)
        assert isinstance(a, np.ndarray) and a.shape == (2, 1), f.name
        expect = bool if f.name in ("far_in_validity_range", "valid", "at_floor") else np.float64
        assert a.dtype == expect, f.name
    assert np.all(b.shadowing_db == 0.0) and np.all(b.fading_db == 0.0)
    # Arrays are the result's own: writing to one does not change another.
    b.received_power_dbm[0, 0] = 0.0
    assert b.blended_loss_db[0, 0] != 0.0


# --- the floor at the dipole's null -------------------------------------------------------------


def test_null_floor(tmp_path):
    lk, tx = make_link(make_site(tmp_path), pattern="half_wave_dipole")
    lat, lon = enu_points([0.0, 30.0, 150.0, 800.0], [0.0, 0.0, 0.0, 0.0])
    args = (tx, lat, lon, [LAT0], [LON0], [160.0])
    plain = lk.received_power_batch(*args)
    assert plain.received_power_dbm[0, 0] == -math.inf  # rule 8 stands without a floor
    assert not plain.at_floor.any()

    floored = lk.received_power_batch(*args, null_floor_dbm=-150.0)
    assert floored.received_power_dbm[0, 0] == -150.0 and floored.at_floor[0, 0]
    assert not floored.at_floor[1:].any()
    np.testing.assert_array_equal(floored.received_power_dbm[1:], plain.received_power_dbm[1:])
    for f in fields(link.BatchResult):  # components keep their true values
        if f.name not in ("received_power_dbm", "at_floor"):
            np.testing.assert_array_equal(getattr(floored, f.name), getattr(plain, f.name), err_msg=f.name)
    assert floored.blended_loss_db[0, 0] == math.inf

    # A floor above some finite values replaces exactly those below it.
    level = float(np.median(plain.received_power_dbm[1:]))
    high = lk.received_power_batch(*args, null_floor_dbm=level)
    below = plain.received_power_dbm < level
    np.testing.assert_array_equal(high.at_floor, below)
    np.testing.assert_array_equal(high.received_power_dbm, np.where(below, level, plain.received_power_dbm))


# --- outside the terrain data -------------------------------------------------------------------


def test_outside_terrain_error_is_a_value_error():
    assert issubclass(terrain.OutsideTerrainError, ValueError)


def test_received_power_raises_outside_terrain_error(tmp_path):
    lk, tx = make_link(make_site(tmp_path))
    far_away = at(tx, LAT0 + 1.0, LON0)
    with pytest.raises(terrain.OutsideTerrainError, match=r"1 point\(s\) are not covered.*first: lat 55\.43"):
        lk.received_power(far_away, GeoPoint(LAT0, LON0, 160.0), LEVEL)
    # Through the profile: transmitter covered, the point under the platform not.
    with pytest.raises(terrain.OutsideTerrainError, match="not covered"):
        lk.received_power(tx, GeoPoint(LAT0 + 0.2, LON0, 160.0), LEVEL)


def hole_case(tmp_path):
    """No data from 300 to 400 m east. Transmitters: 0 west, clear of the hole; 1 east, its paths to the
    platforms crossing the hole; 2 inside the hole; 3 just north of the reference."""
    lk, tx = make_link(make_site(tmp_path, hole_east_m=(300.0, 400.0)))
    lat, lon = enu_points([-200.0, 600.0, 350.0, 0.0], [0.0, 0.0, 0.0, 150.0])
    p_lat, p_lon = enu_points([0.0, 700.0], [0.0, 0.0])  # platform 1 is east of the hole
    return lk, tx, lat, lon, p_lat, p_lon, np.array([160.0, 160.0])


def test_outside_raise(tmp_path):
    lk, tx, lat, lon, p_lat, p_lon, p_amsl = hole_case(tmp_path)
    with pytest.raises(terrain.OutsideTerrainError, match=r"1 point\(s\) are not covered"):  # transmitter 2
        lk.received_power_batch(tx, lat, lon, p_lat, p_lon, p_amsl)
    with pytest.raises(terrain.OutsideTerrainError, match=r"point\(s\) on the terrain profiles of 3 transmitter-platform pair"):
        lk.received_power_batch(tx, lat[[0, 1, 3]], lon[[0, 1, 3]], p_lat, p_lon, p_amsl)
    with pytest.raises(ValueError, match="not covered"):  # still caught as a ValueError
        lk.received_power_batch(tx, lat, lon, p_lat, p_lon, p_amsl, outside="raise")


def test_outside_mask_matches_received_power_pair_by_pair(tmp_path):
    lk, tx, lat, lon, p_lat, p_lon, p_amsl = hole_case(tmp_path)
    b = lk.received_power_batch(tx, lat, lon, p_lat, p_lon, p_amsl, outside="mask", null_floor_dbm=-300.0)
    expect_valid = np.array([[True, False], [False, True], [False, False], [True, False]])
    np.testing.assert_array_equal(b.valid, expect_valid)
    for f in fields(link.BatchResult):
        a = getattr(b, f.name)
        if a.dtype == np.float64:
            assert np.all(np.isnan(a[~b.valid])), f.name
            assert not np.any(np.isnan(a[b.valid]) & (f.name not in ("far_loss_db", "far_basic_loss_db", "far_height_correction_db"))), f.name
    assert not b.far_in_validity_range[~b.valid].any() and not b.at_floor[~b.valid].any()
    for i in range(lat.size):
        for j in range(p_lat.size):
            platform = GeoPoint(float(p_lat[j]), float(p_lon[j]), float(p_amsl[j]))
            if b.valid[i, j]:
                res = lk.received_power(at(tx, lat[i], lon[i]), platform, LEVEL)
                assert max(compare_pair(res, b, i, j).values()) <= TOL
            else:
                with pytest.raises(terrain.OutsideTerrainError):
                    lk.received_power(at(tx, lat[i], lon[i]), platform, LEVEL)


# --- inputs -------------------------------------------------------------------------------------


@pytest.mark.parametrize("kwargs,match", [
    (dict(outside="clip"), "outside"),
    (dict(null_floor_dbm=float("nan")), "null_floor_dbm"),
    (dict(tx_lon_deg=[LON0, LON0]), "same length"),
    (dict(platform_amsl_m=[160.0, 170.0]), "same length"),
    (dict(tx_lat_deg=[[LAT0]], tx_lon_deg=[[LON0]]), "1-D"),
    (dict(tx_lat_deg=[float("nan")]), "tx_lat_deg must be finite"),
    (dict(platform_lat_deg=[95.0]), "platform_lat_deg"),
    (dict(attitude=[LEVEL, LEVEL]), "attitude"),
    (dict(attitude=["level"]), "attitude"),
])
def test_bad_inputs(tmp_path, kwargs, match):
    lk, tx = make_link(make_site(tmp_path))
    args = dict(transmitter=tx, tx_lat_deg=[LAT0], tx_lon_deg=[LON0], platform_lat_deg=[LAT0],
                platform_lon_deg=[LON0], platform_amsl_m=[160.0])
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        lk.received_power_batch(**args)


def test_signature():
    import inspect

    params = inspect.signature(link.Link.received_power_batch).parameters
    assert list(params) == ["self", "transmitter", "tx_lat_deg", "tx_lon_deg", "platform_lat_deg", "platform_lon_deg",
                            "platform_amsl_m", "attitude", "null_floor_dbm", "outside", "workers"]
    assert params["null_floor_dbm"].kind is inspect.Parameter.KEYWORD_ONLY and params["null_floor_dbm"].default is None
    assert params["outside"].kind is inspect.Parameter.KEYWORD_ONLY and params["outside"].default == "raise"
    assert params["attitude"].default is None
    assert params["workers"].kind is inspect.Parameter.KEYWORD_ONLY and params["workers"].default is None


def test_version():
    import rf_prop
    from importlib import metadata

    assert rf_prop.__version__ == metadata.version("rf_prop")
