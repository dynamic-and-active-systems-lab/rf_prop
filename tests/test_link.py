"""Tests for models/link.py, the received-power combination. Owned by the coordinator.

The drone antenna module (task w1-4) is not merged yet, so these tests replace the antenna with
an isotropic one. Tests with the real patterns are added when it lands.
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


@pytest.fixture(autouse=True)
def isotropic_drone_antenna(monkeypatch):
    monkeypatch.setattr(link, "_pattern", lambda name: None)
    monkeypatch.setattr(link, "_rx_gain_dbi", lambda pattern, mount, attitude, e, n, u: np.zeros(np.shape(e)))


def flat_site(tmp_path: Path, height_m=100.0, surface="bare_earth", clutter=None) -> SiteSpec:
    d = 1.0 / 3600.0
    n = 1200
    west, north = LON0 - 0.15, LAT0 + 0.15
    values = np.full((n, n), height_m, dtype="float32")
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


def scenario(site, tag_height_m=0.05, pol="vertical", blend=(250.0, 500.0)) -> tuple[ScenarioSpec, TagSpec]:
    tag = TagSpec(id="t", position=GeoPoint(LAT0, LON0), height_agl_m=tag_height_m,
                  frequency_hz=F_HZ, eirp_dbm=-20.0, polarization=pol)
    rx = ReceiverSpec("hf_plus", -160.0, 1.0, AntennaSpec("isotropic", "hanging", 0.0))
    sc = ScenarioSpec(name="t", path=Path("t.yaml"), seed=1, site=site, tags=(tag,), receiver=rx,
                      propagation=PropagationSpec(blend_start_m=blend[0], blend_end_m=blend[1]))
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
        sc, tag = scenario(flat_site(tmp_path / surface, surface=surface, clutter=forest))
        link.Link(sc).received_power(tag, drone_at(800.0, 60.0), LEVEL)
    assert np.all(seen[0] == 0.0)
    assert np.all(seen[1] == 15.0)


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
