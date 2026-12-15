"""Tests for uavrt_sim/maps: volumes, sections, exports and the command line. Owned by task w2-1.

Everything runs on a synthetic site: a GeoTIFF with a 60 m hill, written in the test, with no
data east of longitude EDGE_LON, so the NaN handling can be checked. The tag "t-off" sits off the
grid; "t-ref" sits exactly on the site's reference point, so a grid point is straight above it.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

from rf_prop import cli as top_cli
from rf_prop.io import signal_files
from rf_prop.maps import cli as maps_cli
from rf_prop.maps import export, volume
from rf_prop import geometry
from rf_prop.link import Link
from rf_prop.scenario import load_scenario
from rf_prop.types import Attitude, GeoPoint

LAT0, LON0 = 54.5, -2.5
EDGE_LON = -2.488  # no elevation data east of this (about 780 m east of the reference point)
LEVEL = Attitude(0.0, 0.0, 0.0)
HEIGHTS = (20.0, 60.0)


def write_site(root: Path) -> Path:
    """Site and scenario files plus the elevation GeoTIFF; returns the scenario path."""
    data = root / "data" / "synthetic"
    (data / "dem").mkdir(parents=True)
    d = 1.0 / 3600.0  # 1 arc second
    west, north = LON0 - 0.06, LAT0 + 0.04
    nx, ny = int(0.12 / d), int(0.08 / d)
    lon = west + (np.arange(nx) + 0.5) * d
    lat = north - (np.arange(ny) + 0.5) * d
    LON, LAT = np.meshgrid(lon, lat)
    x = (LON - LON0) * 111_320.0 * math.cos(math.radians(LAT0))
    y = (LAT - LAT0) * 111_320.0
    z = 100.0 + 60.0 * np.exp(-((x - 500.0) ** 2 + (y - 500.0) ** 2) / (2 * 300.0**2))
    z[LON > EDGE_LON] = -9999.0
    with rasterio.open(data / "dem" / "hill.tif", "w", driver="GTiff", width=nx, height=ny, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(west, north, d, d), nodata=-9999.0) as dst:
        dst.write(z.astype("float32"), 1)
    site_dir = root / "sites" / "synthetic"
    site_dir.mkdir(parents=True)
    (site_dir / "site.yaml").write_text(
        "name: synthetic\n"
        f"reference: {{lat_deg: {LAT0}, lon_deg: {LON0}}}\n"
        f"bounds: {{south_deg: {LAT0 - 0.02}, north_deg: {LAT0 + 0.02}, west_deg: {LON0 - 0.03}, east_deg: {LON0 + 0.03}}}\n"
        "elevation_sources:\n"
        "  - {name: hill, type: file, path: dem/*.tif, vertical_datum: egm2008, surface: bare_earth}\n"
        "default_elevation: [hill]\n"
        "ground_type: medium_dry_ground\n"
        "clutter: {clutter_class: forest, height_m: 10}\n"
    )
    sc = root / "scenario.yaml"
    off_lat = LAT0 - 37.0 / 111_320.0
    off_lon = LON0 - 53.0 / (111_320.0 * math.cos(math.radians(LAT0)))
    sc.write_text(
        "name: synthetic-test\n"
        "seed: 1\n"
        "site: sites/synthetic/site.yaml\n"
        "transmitters:\n"
        f"  - {{id: t-off, lat_deg: {off_lat!r}, lon_deg: {off_lon!r}, height_agl_m: 0.05, frequency_hz: 150.0e6,"
        " eirp_dbm: -20, polarization: vertical}\n"
        f"  - {{id: t-ref, lat_deg: {LAT0}, lon_deg: {LON0}, height_agl_m: 0.05, frequency_hz: 150.5e6,"
        " eirp_dbm: -20, polarization: horizontal, polarization_loss_max_db: 10}\n"
        "receiver:\n"
        "  type: hf_plus\n"
        "  noise_floor_dbm_per_hz: -160\n"
        "  cable_loss_db: 1.0\n"
        "  antenna: {pattern: half_wave_dipole, mount: hanging, height_below_platform_m: 4.6}\n"
    )
    return sc


@pytest.fixture
def scenario_path(tmp_path, monkeypatch):
    monkeypatch.setenv("UAVRT_SIM_DATA", str(tmp_path / "data"))
    return write_site(tmp_path)


@pytest.fixture
def sc(scenario_path):
    return load_scenario(scenario_path)


@pytest.fixture
def lk(sc):
    return Link(sc)


def small_volume(sc, lk, **kw):
    args = dict(spacing_m=100.0, heights_agl_m=HEIGHTS, extent_m=1200.0, components=True, link_model=lk)
    args.update(kw)
    return volume.compute_volume(sc, **args)


def direct(lk, sc, tag, lat, lon, h):
    ground = float(lk.dem.elevation_amsl_m(lat, lon))
    drone = GeoPoint(float(lat), float(lon), ground + h + sc.receiver.antenna.height_below_platform_m)
    return lk.received_power(tag, drone, LEVEL)


# --- volumes -----------------------------------------------------------------------------------


def test_volume_follows_contract_and_round_trips(sc, lk, tmp_path):
    ds = small_volume(sc, lk)
    signal_files.validate_volume(ds)
    back = signal_files.read(signal_files.write(ds, tmp_path / "v.nc"))
    np.testing.assert_array_equal(back["received_power_dbm"].values, ds["received_power_dbm"].values)
    for a in ("scenario_yaml", "site_yaml", "code_version", "created_utc", "elevation_sources", "noise_floor_dbm_per_hz"):
        assert back.attrs[a] == ds.attrs[a]
    assert "name: synthetic-test" in ds.attrs["scenario_yaml"]
    assert "name: synthetic\n" in ds.attrs["site_yaml"]
    assert ds.attrs["noise_floor_dbm_per_hz"] == -160.0
    assert list(ds["tag_id"].values) == ["t-off", "t-ref"]
    # Grid on whole multiples of the spacing from the reference point, strictly increasing.
    assert np.allclose(ds["east_m"].values % 100.0, 0.0)
    assert np.all(np.diff(ds["north_m"].values) == 100.0)


def test_volume_points_equal_direct_link_calls(sc, lk):
    ds = small_volume(sc, lk)
    p = ds["received_power_dbm"].values
    E, N = np.meshgrid(ds["east_m"].values, ds["north_m"].values)
    t = 0
    tag = sc.transmitters[t]
    d = np.hypot(E - ds["tag_east_m"].values[t], N - ds["tag_north_m"].values[t])
    finite = np.isfinite(p[t, 1])
    # A near point, one in the blend band and a far one.
    picks = []
    for lo, hi in ((50, 250), (300, 450), (550, 800)):
        ok = np.argwhere(finite & (d > lo) & (d < hi))
        assert ok.size, f"no evaluated point between {lo} and {hi} m"
        picks.append(tuple(ok[0]))
    weights = []
    for i, j in picks:
        for k, h in enumerate(HEIGHTS):
            r = direct(lk, sc, tag, ds["lat_deg"].values[i, j], ds["lon_deg"].values[i, j], h)
            assert p[t, k, i, j] == r.received_power_dbm
            assert ds["near_loss_db"].values[t, k, i, j] == r.near_loss_db
            assert ds["blend_weight"].values[t, k, i, j] == r.blend_weight
            assert ds["rx_gain_direct_dbi"].values[t, k, i, j] == r.rx_gain_direct_dbi
            np.testing.assert_array_equal(ds["far_loss_db"].values[t, k, i, j], r.far_loss_db)
            weights.append(r.blend_weight)
    assert min(weights) == 0.0 and max(weights) == 1.0 and any(0 < w < 1 for w in weights)
    # Ground and lat/lon agree with the elevation data and the local frame.
    i, j = picks[0]
    assert ds["ground_amsl_m"].values[i, j] == float(lk.dem.elevation_amsl_m(ds["lat_deg"].values[i, j], ds["lon_deg"].values[i, j]))
    lat, lon, _ = geometry.enu_to_geodetic(ds["east_m"].values[j], ds["north_m"].values[i], 0.0, GeoPoint(LAT0, LON0, 0.0))
    assert (ds["lat_deg"].values[i, j], ds["lon_deg"].values[i, j]) == (float(lat), float(lon))


def test_point_straight_above_tag_is_minus_inf(sc, lk):
    """The hanging dipole's null straight down (docs/INTERFACES.md section 6, rule 8)."""
    ds = small_volume(sc, lk)
    i = int(np.flatnonzero(ds["north_m"].values == 0.0)[0])
    j = int(np.flatnonzero(ds["east_m"].values == 0.0)[0])
    assert np.all(np.isneginf(ds["received_power_dbm"].values[1, :, i, j]))
    assert ds.attrs["points_not_evaluated"] == 0 or "elevation" in ds.attrs["points_not_evaluated_reasons"]


def test_nan_where_no_elevation_data_and_run_completes(sc, lk):
    # A 2 km square around each tag reaches past EDGE_LON, where the GeoTIFF has no data.
    ds = small_volume(sc, lk, extent_m=2000.0)
    p = ds["received_power_dbm"].values
    no_ground = ~np.isfinite(ds["ground_amsl_m"].values)
    assert no_ground.any() and (~no_ground).any()
    assert np.all(ds["elevation_source_index"].values[no_ground] == -1)
    assert np.all(ds["elevation_source_index"].values[~no_ground] == 0)
    assert np.all(np.isnan(p[:, :, no_ground]))
    assert ds.attrs["points_not_evaluated"] > 0
    # Points with ground under them are evaluated, apart from the null straight above a tag.
    E, N = np.meshgrid(ds["east_m"].values, ds["north_m"].values)
    in_square = (np.abs(E - ds["tag_east_m"].values[0]) <= 1000.0) & (np.abs(N - ds["tag_north_m"].values[0]) <= 1000.0)
    assert np.all(~np.isnan(p[0, 1][in_square & ~no_ground]))
    # Outside a tag's square is NaN too: the union grid is wider than either square.
    assert (~in_square).any() and np.all(np.isnan(p[0][:, ~in_square]))


def test_parallel_run_equals_serial(sc, lk):
    serial = small_volume(sc, lk, spacing_m=200.0)
    parallel = volume.compute_volume(sc, spacing_m=200.0, heights_agl_m=HEIGHTS, extent_m=1200.0, components=True, workers=2)
    for name in ("received_power_dbm", "far_loss_db", "blend_weight", "ground_amsl_m"):
        np.testing.assert_array_equal(parallel[name].values, serial[name].values)


def test_heights_and_grid_arguments_are_checked(sc, lk):
    with pytest.raises(ValueError, match="heights_agl_m"):
        small_volume(sc, lk, heights_agl_m=(0.0, 10.0))
    with pytest.raises(ValueError, match="spacing_m"):
        volume.volume_grid(sc, spacing_m=-5.0)
    with pytest.raises(ValueError, match="extent_m"):
        volume.volume_grid(sc, spacing_m=100.0, extent_m=50.0)


# --- sections ----------------------------------------------------------------------------------


def test_section_follows_contract_and_matches_link(sc, lk, tmp_path):
    s = volume.compute_section(sc, "t-off", azimuth_deg=45.0, length_m=700.0, heights_agl_m=HEIGHTS,
                               components=True, link_model=lk)
    signal_files.validate_section(s)
    signal_files.read(signal_files.write(s, tmp_path / "s.nc"))
    along = s["along_m"].values
    assert along[0] == 0.0 and along[-1] == pytest.approx(700.0, abs=1e-6)
    assert np.max(np.diff(along)) <= 5.0 + 1e-9
    assert s.attrs["tag_id"] == "t-off"
    assert (s.attrs["start_lat_deg"], s.attrs["start_lon_deg"]) == (sc.transmitters[0].position.lat_deg, sc.transmitters[0].position.lon_deg)
    # Straight above the tag: the dipole's null.
    assert np.all(np.isneginf(s["received_power_dbm"].values[:, 0]))
    for n in (10, 70, 130):  # 50 m, 350 m and 650 m out
        for k, h in enumerate(HEIGHTS):
            r = direct(lk, sc, sc.transmitters[0], s["lat_deg"].values[n], s["lon_deg"].values[n], h)
            assert s["received_power_dbm"].values[k, n] == r.received_power_dbm
    # The terrain profile under the line comes from the elevation data, with the site's clutter.
    assert s["ground_amsl_m"].values[70] == float(lk.dem.elevation_amsl_m(s["lat_deg"].values[70], s["lon_deg"].values[70]))
    assert np.all(s["clutter_height_m"].values == 10.0)
    assert s["ground_amsl_m"].values.max() > 150.0  # it crosses the hill


def test_section_to_a_point_and_argument_checks(sc, lk):
    end = (LAT0 + 0.003, LON0 + 0.001)
    s = volume.compute_section(sc, "t-ref", to_lat_lon=end, heights_agl_m=(30.0,), link_model=lk)
    assert (s.attrs["end_lat_deg"], s.attrs["end_lon_deg"]) == end
    assert (float(s["lat_deg"].values[-1]), float(s["lon_deg"].values[-1])) == end
    with pytest.raises(ValueError, match="spacing_m"):
        volume.compute_section(sc, "t-ref", to_lat_lon=end, spacing_m=10.0, link_model=lk)
    with pytest.raises(ValueError, match="tag_id"):
        volume.compute_section(sc, "nope", to_lat_lon=end, link_model=lk)
    with pytest.raises(ValueError, match="either"):
        volume.compute_section(sc, "t-ref", azimuth_deg=10.0, link_model=lk)


def test_section_past_the_data_edge_is_nan(sc, lk):
    s = volume.compute_section(sc, "t-ref", azimuth_deg=90.0, length_m=1200.0, heights_agl_m=(30.0,), link_model=lk)
    no_ground = ~np.isfinite(s["ground_amsl_m"].values)
    assert no_ground.any() and np.all(np.isnan(s["received_power_dbm"].values[:, no_ground]))
    assert np.all(s["elevation_source_index"].values[no_ground] == -1)
    assert s.attrs["points_not_evaluated"] > 0


# --- exports -----------------------------------------------------------------------------------


def test_geotiff_puts_tag_cell_at_tag_position(sc, lk, tmp_path):
    ds = small_volume(sc, lk)
    path = signal_files.write(ds, tmp_path / "v.nc")
    paths = export.export(path, tmp_path / "out")
    tifs = [p for p in paths if p.suffix == ".tif"]
    assert len(tifs) == 2 * len(HEIGHTS)
    for t, tag in enumerate(sc.transmitters):
        e, n, _ = geometry.geodetic_to_enu(tag.position.lat_deg, tag.position.lon_deg, 0.0, GeoPoint(LAT0, LON0, 0.0))
        j = int(np.argmin(np.abs(ds["east_m"].values - e)))
        i = int(np.argmin(np.abs(ds["north_m"].values - n)))
        with rasterio.open(tmp_path / "out" / f"{tag.id}_60m_agl.tif") as r:
            x, y = Transformer.from_crs("EPSG:4326", r.crs, always_xy=True).transform(tag.position.lon_deg, tag.position.lat_deg)
            row, col = r.index(x, y)
            # The cell holding the tag's latitude and longitude is the grid point nearest the tag...
            assert (r.height - 1 - row, col) == (i, j)
            # ...its center is that grid point's latitude and longitude...
            cx, cy = r.xy(row, col)
            lon_c, lat_c = Transformer.from_crs(r.crs, "EPSG:4326", always_xy=True).transform(cx, cy)
            assert lat_c == pytest.approx(ds["lat_deg"].values[i, j], abs=1e-8)
            assert lon_c == pytest.approx(ds["lon_deg"].values[i, j], abs=1e-8)
            band = r.read(1)
            want = ds["received_power_dbm"].values[t, 1, i, j]
            if np.isneginf(want):  # t-ref: straight above the tag, written as nodata
                assert np.isnan(band[row, col]) and r.tags()["pattern_nulls_written_as_nodata"] == "1"
            else:
                assert band[row, col] == np.float32(want)
            # Every cell matches the volume, north up.
            np.testing.assert_array_equal(band[::-1], np.where(np.isfinite(ds["received_power_dbm"].values[t, 1]),
                                                               ds["received_power_dbm"].values[t, 1], np.nan).astype(np.float32))


def test_kmz_is_a_zip_with_valid_kml(sc, lk, tmp_path):
    ds = small_volume(sc, lk)
    path = signal_files.write(ds, tmp_path / "v.nc")
    kmz = [p for p in export.export(path, tmp_path / "out") if p.suffix == ".kmz"][0]
    with zipfile.ZipFile(kmz) as z:
        names = z.namelist()
        assert names[0] == "doc.kml"
        root = ET.fromstring(z.read("doc.kml"))
        ns = {"k": "http://www.opengis.net/kml/2.2"}
        assert root.tag == "{http://www.opengis.net/kml/2.2}kml"
        marks = root.findall(".//k:Placemark", ns)
        assert [m.find("k:name", ns).text for m in marks] == ["t-off", "t-ref"]
        lon, lat, _ = (float(v) for v in marks[1].find(".//k:coordinates", ns).text.split(","))
        assert (lat, lon) == (LAT0, LON0)
        overlays = root.findall(".//k:GroundOverlay", ns)
        assert len(overlays) == 2 * len(HEIGHTS)
        for o in overlays + root.findall(".//k:ScreenOverlay", ns):
            href = o.find(".//k:href", ns).text
            assert z.read(href)[:8] == b"\x89PNG\r\n\x1a\n"
        box = overlays[0].find("k:LatLonBox", ns)
        assert float(box.find("k:south", ns).text) < LAT0 < float(box.find("k:north", ns).text)


def test_export_one_height(sc, lk, tmp_path):
    ds = small_volume(sc, lk)
    path = signal_files.write(ds, tmp_path / "v.nc")
    paths = export.export(path, tmp_path / "out", height_m=20.0)
    assert sorted(p.name for p in paths if p.suffix == ".tif") == ["t-off_20m_agl.tif", "t-ref_20m_agl.tif"]
    with pytest.raises(ValueError, match="height_m"):
        export.export(path, tmp_path / "out2", height_m=25.0)


def test_png_and_colors():
    rgba = export.colorize(np.array([[-150.0, -100.0, np.nan, -np.inf]]), -150.0, -100.0)
    assert tuple(rgba[0, 0]) == (68, 1, 84, 255) and tuple(rgba[0, 1]) == (253, 231, 37, 255)
    assert rgba[0, 2, 3] == 0 and rgba[0, 3, 3] == 0
    png = export.png_bytes(rgba)
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and png[12:16] == b"IHDR"


# --- command line ------------------------------------------------------------------------------


@pytest.mark.parametrize("command", ["prefetch", "volume", "section", "export"])
def test_help_runs(command, capsys):
    with pytest.raises(SystemExit) as e:
        top_cli.main([command, "--help"])
    assert e.value.code == 0
    assert "usage: rf-prop" in capsys.readouterr().out


def test_cli_volume_section_export(scenario_path, tmp_path, capsys):
    out = tmp_path / "run" / "signal_volume.nc"
    assert top_cli.main(["volume", str(scenario_path), "--spacing-m", "200", "--heights-m", "30,60",
                         "--extent-m", "800", "--workers", "1", "--out", str(out)]) == 0
    ds = signal_files.read(out)
    assert list(ds["height_agl_m"].values) == [30.0, 60.0] and "near_loss_db" not in ds
    capsys.readouterr()
    assert top_cli.main(["section", str(scenario_path), "--tag", "t-off", "--azimuth-deg", "200", "--length-m", "300",
                         "--heights-m", "30"]) == 0
    printed = capsys.readouterr().out
    sec = Path(printed.split("wrote ")[1].split("\n")[0])
    # Runs go to data_dir()/runs/<scenario name>/<UTC time>/.
    assert sec.parent.parent == tmp_path / "data" / "runs" / "synthetic-test"
    signal_files.read(sec)
    assert top_cli.main(["export", str(out)]) == 0
    assert (out.parent / "export" / "synthetic-test.kmz").is_file()
    assert maps_cli.main(["section", str(scenario_path)]) == 2  # neither --to nor --azimuth-deg
