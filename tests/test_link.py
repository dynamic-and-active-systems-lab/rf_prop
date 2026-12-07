"""Tests for models/link.py, the received-power combination. Owned by the coordinator.

Most tests use the isotropic drone antenna, so the propagation parts are checked on their own;
test_dipole_null_and_offset_peak uses the real half-wave dipole.
"""

import math
from pathlib import Path

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

from uavrt_sim.models import geometry, link, terrain_model, tworay  # noqa: E402
from uavrt_sim.models.scenario import (  # noqa: E402
    AntennaSpec,
    Bounds,
    ElevationSource,
    PropagationSpec,
    ReceiverSpec,
    ScenarioSpec,
    SiteSpec,
    TagSpec,
)
from uavrt_sim.models.types import Attitude, ClutterSpec, GeoPoint  # noqa: E402

LAT0, LON0 = 54.43, -2.96
F_HZ = 173.3e6
LEVEL = Attitude(0.0, 0.0, 0.0)


def flat_site(tmp_path: Path, height_m=100.0, surface="bare_earth", clutter=None, slope_east=0.0) -> SiteSpec:
    """A synthetic site: level at height_m, or rising eastward by slope_east (rise over run)."""
    d = 1.0 / 3600.0
    n = 1200
    west, north = LON0 - 0.15, LAT0 + 0.15
    lon = west + (np.arange(n) + 0.5) * d
    east_m = (lon - LON0) * 111_320.0 * math.cos(math.radians(LAT0))
    values = np.tile(height_m + slope_east * east_m, (n, 1)).astype("float32")
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "flat.tif"
    with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(west, north, d, d)) as dst:
        dst.write(values, 1)
    return SiteSpec(
        name="flat", folder=tmp_path,
        reference=GeoPoint(LAT0, LON0),
        bounds=Bounds(LAT0 - 0.1, LAT0 + 0.1, LON0 - 0.1, LON0 + 0.1),
        elevation_sources=(ElevationSource("flat", "file", path, "egm2008", surface),),
        default_elevation=("flat",),
        ground_type="medium_dry_ground", ground=None, clutter=clutter,
    )


def scenario(site, tag_height_m=0.05, pol="vertical", blend=(250.0, 500.0), path_clutter=False,
             cover=None) -> tuple[ScenarioSpec, TagSpec]:
    tag = TagSpec(id="t", position=GeoPoint(LAT0, LON0), height_agl_m=tag_height_m,
                  frequency_hz=F_HZ, eirp_dbm=-20.0, polarization=pol, cover=cover)
    rx = ReceiverSpec("hf_plus", -160.0, 1.0, AntennaSpec("isotropic", "hanging", 0.0))
    sc = ScenarioSpec(name="t", path=Path("t.yaml"), seed=1, site=site, tags=(tag,), receiver=rx,
                      propagation=PropagationSpec(blend_start_m=blend[0], blend_end_m=blend[1],
                                                  path_clutter=path_clutter))
    return sc, tag


def drone_at(distance_m, height_agl_m, azimuth_deg=90.0, ground_m=100.0) -> GeoPoint:
    lat, lon, _ = geometry.enu_to_geodetic(distance_m * math.sin(math.radians(azimuth_deg)),
                                          distance_m * math.cos(math.radians(azimuth_deg)), 0.0,
                                          GeoPoint(LAT0, LON0, 0.0))
    return GeoPoint(float(lat), float(lon), ground_m + height_agl_m)


def test_near_range_is_two_ray(tmp_path):
    sc, tag = scenario(flat_site(tmp_path))
    r = link.Link(sc).received_power(tag, drone_at(100.0, 30.0), LEVEL)
    ground = tworay.ground_constants("medium_dry_ground", F_HZ)
    expect = tworay.two_ray(0.05, 30.0, r.ground_distance_m, F_HZ, ground, "vertical").transmission_loss_db
    assert r.blend_weight == 0.0 and math.isnan(r.far_loss_db)
    assert r.near_loss_db == pytest.approx(float(expect), abs=1e-9)
    assert r.received_power_dbm == pytest.approx(-20.0 - float(expect) - 1.0, abs=1e-9)
    assert r.ground_distance_m == pytest.approx(100.0, rel=1e-6)


def test_far_range_is_p1812_with_height_correction(tmp_path):
    sc, tag = scenario(flat_site(tmp_path))
    r = link.Link(sc).received_power(tag, drone_at(800.0, 60.0), LEVEL)
    assert r.blend_weight == 1.0
    ground = tworay.ground_constants("medium_dry_ground", F_HZ)
    tr = lambda h: float(tworay.two_ray(h, 60.0, r.ground_distance_m, F_HZ, ground, "vertical").transmission_loss_db)  # noqa: E731
    assert r.far_height_correction_db == pytest.approx(tr(0.05) - tr(1.0), abs=1e-9)
    assert r.far_loss_db == pytest.approx(r.far_basic_loss_db + r.far_height_correction_db, abs=1e-9)
    assert r.blended_loss_db == r.far_loss_db
    assert r.notes["far"]["tag_height_evaluated_m"] == 1.0


def test_tag_above_one_meter_has_no_correction(tmp_path):
    sc, tag = scenario(flat_site(tmp_path), tag_height_m=1.5)
    r = link.Link(sc).received_power(tag, drone_at(800.0, 60.0), LEVEL)
    assert r.far_height_correction_db == 0.0


def test_blend_has_no_jumps(tmp_path):
    sc, tag = scenario(flat_site(tmp_path))
    lk = link.Link(sc)
    d = np.linspace(200.0, 560.0, 37)
    p = np.array([lk.received_power(tag, drone_at(x, 60.0), LEVEL).received_power_dbm for x in d])
    steps = np.abs(np.diff(p))
    # 10 m steps; a jump at a band edge would show as one step far larger than its neighbors.
    assert steps.max() < 3.0 * np.median(steps) + 0.5


def test_surface_points_get_no_clutter(tmp_path, monkeypatch):
    seen = []
    real = terrain_model.terrain_loss

    def spy(profile, *a, **k):
        seen.append(profile.clutter_height_m.copy())
        return real(profile, *a, **k)

    monkeypatch.setattr(terrain_model, "terrain_loss", spy)
    forest = ClutterSpec("forest", 15.0)
    for surface in ("surface", "bare_earth"):
        sc, tag = scenario(flat_site(tmp_path / surface, surface=surface, clutter=forest), path_clutter=True)
        link.Link(sc).received_power(tag, drone_at(800.0, 60.0), LEVEL)
    assert np.all(seen[0] == 0.0)
    assert np.all(seen[1] == 15.0)


def test_site_clutter_stays_off_the_path_by_default(tmp_path, monkeypatch):
    seen = []
    real = terrain_model.terrain_loss

    def spy(profile, *a, **k):
        seen.append(profile.clutter_height_m)
        return real(profile, *a, **k)

    monkeypatch.setattr(terrain_model, "terrain_loss", spy)
    sc, tag = scenario(flat_site(tmp_path, clutter=ClutterSpec("forest", 15.0)))
    link.Link(sc).received_power(tag, drone_at(800.0, 60.0), LEVEL)
    assert seen and all(h is None or np.all(np.asarray(h) == 0.0) for h in seen)


def test_tag_cover_loss_is_subtracted_and_grows_at_low_angles(tmp_path):
    from uavrt_sim.models import cover
    from uavrt_sim.models.scenario import TagCoverSpec

    site = flat_site(tmp_path)
    bare_sc, bare_tag = scenario(site)
    canopy = TagCoverSpec(canopy_height_m=15.0)
    sc, tag = scenario(site, cover=canopy)
    out = {}
    for d in (20.0, 300.0):
        r0 = link.Link(bare_sc).received_power(bare_tag, drone_at(d, 60.0), LEVEL)
        r1 = link.Link(sc).received_power(tag, drone_at(d, 60.0), LEVEL)
        expect = cover.cover_loss_db(canopy, F_HZ, 0.05, -r1.elevation_at_drone_deg)
        assert r1.tag_cover_loss_db == pytest.approx(expect, abs=1e-9)
        assert r0.received_power_dbm - r1.received_power_dbm == pytest.approx(expect, abs=1e-9)
        assert r0.tag_cover_loss_db == 0.0
        out[d] = expect
    assert out[300.0] > out[20.0] > 0.0


def test_drone_straight_overhead(tmp_path, monkeypatch):
    monkeypatch.setattr(terrain_model, "terrain_loss", lambda *a, **k: pytest.fail("far model called"))
    sc, tag = scenario(flat_site(tmp_path))
    r = link.Link(sc).received_power(tag, drone_at(0.0, 40.0), LEVEL)
    assert r.ground_distance_m == pytest.approx(0.0, abs=1e-6)
    assert math.isfinite(r.received_power_dbm)
    assert r.elevation_at_drone_deg == pytest.approx(-90.0, abs=1e-3)


def test_horizontal_tag_is_weaker_near_the_ground(tmp_path):
    vs, vt = scenario(flat_site(tmp_path / "v"), pol="vertical")
    hs, ht = scenario(flat_site(tmp_path / "h"), pol="horizontal")
    pv = link.Link(vs).received_power(vt, drone_at(150.0, 20.0), LEVEL).received_power_dbm
    ph = link.Link(hs).received_power(ht, drone_at(150.0, 20.0), LEVEL).received_power_dbm
    assert ph < pv - 5.0


def test_far_model_skipped_when_drone_is_on_the_ground(tmp_path):
    sc, tag = scenario(flat_site(tmp_path))
    r = link.Link(sc).received_power(tag, drone_at(800.0, 0.5), LEVEL)
    assert "far_unavailable" in r.notes and r.blend_weight == 0.0
    assert r.blended_loss_db == r.near_loss_db


def test_slope_has_no_jumps_and_matches_tilted_two_ray(tmp_path):
    """On a uniform 15% slope, a drone 10 m above the ground anywhere near the tag must not fall
    below the near model's plane (the 50 dB steps task w2-1 found with a level plane)."""
    slope = 0.15
    sc, tag = scenario(flat_site(tmp_path, slope_east=slope))
    lk = link.Link(sc)
    angles = np.radians(np.arange(0, 360, 10))
    powers = []
    for a in angles:
        d = 150.0
        dr = drone_at(d, 0.0, azimuth_deg=math.degrees(a))
        ground = float(lk.dem.elevation_amsl_m(dr.lat_deg, dr.lon_deg))
        r = lk.received_power(tag, GeoPoint(dr.lat_deg, dr.lon_deg, ground + 10.0), LEVEL)
        assert "near_rx_height_clamped_from_m" not in r.notes
        powers.append(r.received_power_dbm)
    steps = np.abs(np.diff(np.r_[powers, powers[0]]))
    assert steps.max() < 6.0
    # Straight across the slope (north), the plane's tilt is zero along the path: level case.
    dr = drone_at(150.0, 0.0, azimuth_deg=0.0)
    g = float(lk.dem.elevation_amsl_m(dr.lat_deg, dr.lon_deg))
    r = lk.received_power(tag, GeoPoint(dr.lat_deg, dr.lon_deg, g + 10.0), LEVEL)
    assert abs(r.notes["near_plane_slope_deg"]) < 0.5


def test_uphill_drone_uses_heights_above_the_slope(tmp_path):
    """Uphill and downhill at the same height above the local ground give similar near losses;
    with a level plane the downhill one was clamped to height 0."""
    sc, tag = scenario(flat_site(tmp_path, slope_east=0.2))
    lk = link.Link(sc)
    out = {}
    for name, az in (("uphill", 90.0), ("downhill", 270.0)):
        dr = drone_at(120.0, 0.0, azimuth_deg=az)
        g = float(lk.dem.elevation_amsl_m(dr.lat_deg, dr.lon_deg))
        out[name] = lk.received_power(tag, GeoPoint(dr.lat_deg, dr.lon_deg, g + 20.0), LEVEL)
    assert out["uphill"].notes["near_plane_slope_deg"] == pytest.approx(math.degrees(math.atan(0.2)), abs=0.5)
    assert out["downhill"].notes["near_plane_slope_deg"] == pytest.approx(-math.degrees(math.atan(0.2)), abs=0.5)
    assert abs(out["uphill"].near_loss_db - out["downhill"].near_loss_db) < 1.0


def test_dipole_null_and_offset_peak(tmp_path):
    from dataclasses import replace

    from uavrt_sim.models.scenario import AntennaSpec

    sc, tag = scenario(flat_site(tmp_path))
    sc = replace(sc, receiver=replace(sc.receiver, antenna=AntennaSpec("half_wave_dipole", "hanging", 0.0)))
    lk = link.Link(sc)
    p = {d: lk.received_power(tag, drone_at(d, 40.0), LEVEL).received_power_dbm for d in (0.0, 10.0, 30.0)}
    assert p[0.0] == -math.inf
    assert p[30.0] > p[10.0]
