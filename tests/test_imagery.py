"""Tests for rf_prop/imagery.py: tile downloads, keys, resampling and the hillshade. Task rp1-3.

No network and no real key: the tile server is a stand-in for urllib.request.urlopen that draws
small fixture tiles on request. Each tile carries a color gradient tied to its Web Mercator pixel
position, so a resampled picture can be checked against where its pixels really are.
"""

from __future__ import annotations

import io
import logging
import math
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from rf_prop import geometry, imagery, terrain
from rf_prop.maps import export, prefetch
from rf_prop.scenario import load_site
from rf_prop.types import GeoPoint

LAT0, LON0 = -36.885, 175.1825
KEY = "SECRET-key_9f3a7Qz"  # stands in for a real key; must never be stored anywhere
KEY_ENV = "RF_PROP_TEST_TILE_KEY"
URL = "https://tiles.example.org/v1/aerial/{z}/{x}/{y}.png?api={api_key}"
Z = 17  # zoom nearest 1 m per pixel at latitude -36.885


def gradient(gx, gy):
    """The fixture's color at global Web Mercator pixel (gx, gy), zoom Z: smooth across tiles."""
    r = 40.0 + (gx % 2048.0) / 2048.0 * 180.0
    g = 40.0 + (gy % 2048.0) / 2048.0 * 180.0
    return r, g, np.full(np.shape(r), 120.0)


def tile_png(x: int, y: int) -> bytes:
    j, i = np.meshgrid(np.arange(256), np.arange(256))
    r, g, b = gradient(x * 256 + j + 0.5, y * 256 + i + 0.5)
    rgba = np.stack([r, g, b, np.full(r.shape, 255.0)], axis=-1)
    return export.png_bytes(np.round(rgba).astype(np.uint8))


class FakeServer:
    """Stands in for urlopen: serves fixture tiles, records every address asked for."""

    def __init__(self, missing=(), status=None):
        self.urls: list[str] = []
        self.missing = set(missing)
        self.status = status

    def __call__(self, req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        self.urls.append(url)
        if self.status is not None:
            raise urllib.error.HTTPError(url, self.status, "Forbidden", {}, None)
        parts = urllib.parse.urlsplit(url).path.split("/")
        z, x, y = int(parts[-3]), int(parts[-2]), int(parts[-1].split(".")[0])
        assert z == Z
        if (x, y) in self.missing:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return io.BytesIO(tile_png(x, y))


def write_site(root: Path, imagery_yaml: str) -> Path:
    """A site near Ponui with a tilted-plane elevation GeoTIFF and the given imagery entries."""
    data = root / "data" / "imgtest"
    (data / "dem").mkdir(parents=True)
    d = 1.0 / 3600.0
    west, north = LON0 - 0.02, LAT0 + 0.02
    n = int(0.04 / d)
    lon = west + (np.arange(n) + 0.5) * d
    lat = north - (np.arange(n) + 0.5) * d
    LON, LAT = np.meshgrid(lon, lat)
    x = (LON - LON0) * 111_320.0 * math.cos(math.radians(LAT0))
    y = (LAT - LAT0) * 111_320.0
    z = 50.0 + 0.10 * x - 0.05 * y  # rises to the east and to the south
    z[LON > LON0 + 0.005] = -9999.0  # no elevation data east of here
    with rasterio.open(data / "dem" / "plane.tif", "w", driver="GTiff", width=n, height=n, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(west, north, d, d), nodata=-9999.0) as dst:
        dst.write(z.astype("float32"), 1)
    site = root / "site.yaml"
    site.write_text(
        "name: imgtest\n"
        f"reference: {{lat_deg: {LAT0}, lon_deg: {LON0}}}\n"
        f"bounds: {{south_deg: {LAT0 - 0.003}, north_deg: {LAT0 + 0.003}, west_deg: {LON0 - 0.004}, east_deg: {LON0 + 0.004}}}\n"
        "elevation_sources:\n"
        "  - {name: plane, type: file, path: dem/*.tif, vertical_datum: egm2008, surface: bare_earth}\n"
        "default_elevation: [plane]\n"
        "ground_type: medium_dry_ground\n"
        "imagery_sources:\n" + imagery_yaml
    )
    return site


TILES_YAML = (f"  - {{name: aerial, type: xyz_tiles, url: '{URL}', max_zoom: 20, api_key_env: {KEY_ENV}, "
              "license: CC BY 4.0, attribution: 'Test imagery, CC BY 4.0'}\n")


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setenv("RF_PROP_DATA", str(tmp_path / "data"))
    monkeypatch.setenv(KEY_ENV, KEY)
    return load_site(write_site(tmp_path, TILES_YAML))


# --- tile arithmetic ---------------------------------------------------------------------------------


def test_zoom_nearest_one_meter_per_pixel():
    # Ground resolution cos(lat) 2 pi R / (256 2^z): 156 543 m at zoom 0 on the equator.
    assert imagery.zoom_for(0.0, 22) == 17  # 1.19 m per pixel at 17, 0.60 at 18
    assert imagery.zoom_for(LAT0, 22) == Z  # 0.955 m per pixel
    assert imagery.zoom_for(60.0, 22) == 16  # 1.19 m at 16, 0.60 at 17
    assert imagery.zoom_for(LAT0, 15) == 15  # capped by the source's max_zoom


def test_mercator_pixels_and_tile_ranges():
    x, y = imagery.mercator_px(0.0, 0.0, 1)
    assert (float(x), float(y)) == (256.0, 256.0)  # the center of the world at zoom 1
    x, y = imagery.mercator_px(85.0511287798066, -180.0, 3)
    assert float(x) == 0.0 and abs(float(y)) < 1e-6
    tiles = imagery.tiles_for_bounds(LAT0 - 0.003, LAT0 + 0.003, LON0 - 0.004, LON0 + 0.004, Z)
    xs, ys = {t[0] for t in tiles}, {t[1] for t in tiles}
    assert len(tiles) == len(xs) * len(ys) and 2 <= len(xs) <= 6 and 2 <= len(ys) <= 6


# --- downloads and keys --------------------------------------------------------------------------------


def test_prefetch_downloads_tiles_once_and_reads_them_offline(site, tmp_path, monkeypatch):
    server = FakeServer()
    monkeypatch.setattr(urllib.request, "urlopen", server)
    src = site.imagery_sources[0]
    got = imagery.download_tiles(site, src)
    b = site.bounds
    want = imagery.tiles_for_bounds(b.south_deg, b.north_deg, b.west_deg, b.east_deg, Z)
    assert got.zoom == Z and got.tiles == got.fetched == len(want) == len(server.urls) and got.missing == 0
    for x, y in want:
        assert (tmp_path / "data" / "imgtest" / "imagery" / "aerial" / str(Z) / str(x) / f"{y}.png").is_file()
    assert imagery.has_data(site, src)
    again = imagery.download_tiles(site, src)
    assert again.fetched == 0 and len(server.urls) == len(want)
    lines = imagery.check_offline(site)
    assert "read with the network blocked" in lines[0] and "100%" in lines[0]


def test_a_tile_the_server_lacks_is_asked_for_once(site, monkeypatch):
    b = site.bounds
    first = imagery.tiles_for_bounds(b.south_deg, b.north_deg, b.west_deg, b.east_deg, Z)[0]
    server = FakeServer(missing=[first])
    monkeypatch.setattr(urllib.request, "urlopen", server)
    got = imagery.download_tiles(site, site.imagery_sources[0])
    assert got.missing == 1 and got.fetched == got.tiles - 1
    n = len(server.urls)
    assert imagery.download_tiles(site, site.imagery_sources[0]).fetched == 0 and len(server.urls) == n


def test_the_key_is_never_stored_logged_or_shown(site, tmp_path, monkeypatch, caplog):
    """The key reaches only the request: no cache path, file, log line, message or page holds it."""
    caplog.set_level(logging.DEBUG)
    server = FakeServer()
    monkeypatch.setattr(urllib.request, "urlopen", server)
    scenario = tmp_path / "scenario.yaml"
    scenario.write_text(
        "name: imgtest\nseed: 1\nsite: site.yaml\n"
        f"transmitters:\n  - {{id: t, lat_deg: {LAT0}, lon_deg: {LON0}, height_agl_m: 0.05, frequency_hz: 150.0e6, eirp_dbm: -20}}\n"
        "receiver:\n  type: hf_plus\n  noise_floor_dbm_per_hz: -160\n"
        "  antenna: {pattern: half_wave_dipole, mount: hanging, height_below_platform_m: 4.6}\n")
    result = prefetch.prefetch(scenario)
    assert server.urls and all(f"api={KEY}" in u for u in server.urls)  # the key was used...
    printed = "\n".join(result.lines())
    assert "aerial" in printed and KEY not in printed
    assert KEY not in caplog.text and "api=***" in caplog.text  # ...and logged only as ***
    for p in (tmp_path / "data").rglob("*"):
        assert KEY not in str(p)
        if p.is_file():
            assert KEY.encode() not in p.read_bytes()
    # A failed request: the message, its cause and its context carry no key.
    monkeypatch.setattr(urllib.request, "urlopen", FakeServer(status=403))
    for p in (tmp_path / "data" / "imgtest" / "imagery").rglob("*.png"):
        p.unlink()
    with pytest.raises(imagery.ImageryError) as e:
        imagery.download_tiles(site, site.imagery_sources[0])
    assert "403" in str(e.value) and KEY not in str(e.value)
    assert e.value.__cause__ is None and e.value.__context__ is None
    # A page built with the imagery: tests/test_viz_page.py builds one from this site (see there).


def test_missing_key_skips_imagery_but_not_elevation(site, tmp_path, monkeypatch):
    monkeypatch.delenv(KEY_ENV)
    server = FakeServer()
    monkeypatch.setattr(urllib.request, "urlopen", server)
    lines = prefetch.prefetch(tmp_path / "site.yaml").lines()
    text = "\n".join(lines)
    assert "passed" in text and f"aerial: not fetched" in text and KEY_ENV in text
    assert server.urls == []


# --- resampling ---------------------------------------------------------------------------------------


def expected_color(site, east, north):
    lat, lon, _ = geometry.enu_to_geodetic(east, north, 0.0, GeoPoint(LAT0, LON0, 0.0))
    gx, gy = imagery.mercator_px(lat, lon, Z)
    return np.stack(gradient(gx, gy), axis=-1)


def test_resampled_tiles_land_where_they_belong(site, monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", FakeServer())
    imagery.download_tiles(site, site.imagery_sources[0])
    with prefetch.offline():
        pic = imagery.resample(site, "aerial", 30.0, -20.0, 400.0, 2.0)
    assert pic.rgb.shape == (200, 200, 3) and pic.valid.all()
    assert pic.attribution == "Test imagery, CC BY 4.0" and pic.license == "CC BY 4.0"
    assert pic.east_m[0] == pytest.approx(30.0 - 199.0) and pic.north_m[-1] == pytest.approx(-20.0 + 199.0)
    E, N = np.meshgrid(pic.east_m, pic.north_m)
    want = expected_color(site, E, N)
    # Each pixel within one color step (rounding to whole colors, plus interpolation).
    assert np.max(np.abs(pic.rgb.astype(float) - want)) < 1.0
    # One color step is 2048 / 180 = 11.4 Web Mercator pixels at zoom 17, about 10.9 m here. The
    # rounding averages out over the 40 000 pixels, so the mean error measures a shift: 0.05 of a
    # step is about 0.5 m.
    bias = (pic.rgb.astype(float) - want).reshape(-1, 3).mean(axis=0)
    assert abs(bias[0]) < 0.05 and abs(bias[1]) < 0.05
    # Rows run south to north: the green channel (Web Mercator rows, top down) falls to the north.
    assert pic.rgb[-1, 100, 1] < pic.rgb[0, 100, 1]


def test_square_past_the_tiles_is_invalid(site, monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", FakeServer())
    imagery.download_tiles(site, site.imagery_sources[0])
    pic = imagery.resample(site, "aerial", 0.0, 0.0, 3000.0, 10.0)  # wider than the bounds' tiles
    assert pic.valid.any() and not pic.valid.all()
    assert np.all(pic.rgb[~pic.valid] == 0)


def test_file_source_is_read_as_it_is(tmp_path, monkeypatch):
    monkeypatch.setenv("RF_PROP_DATA", str(tmp_path / "data"))
    site = load_site(write_site(tmp_path, "  - {name: ortho, type: file, path: ortho/*.tif, license: CC0, attribution: Mine}\n"))
    # An RGB GeoTIFF in WGS84 whose red rises with longitude and green with latitude.
    folder = tmp_path / "data" / "imgtest" / "ortho"
    folder.mkdir(parents=True)
    d = 1e-5
    w, nth, n = LON0 - 0.005, LAT0 + 0.005, 1000
    lon = w + (np.arange(n) + 0.5) * d
    lat = nth - (np.arange(n) + 0.5) * d
    LON, LAT = np.meshgrid(lon, lat)
    rgb = np.stack([20 + (LON - w) / (n * d) * 200, 20 + (LAT - (nth - n * d)) / (n * d) * 200, np.full(LON.shape, 90.0)])
    with rasterio.open(folder / "a.tif", "w", driver="GTiff", width=n, height=n, count=3, dtype="uint8", crs="EPSG:4326",
                       transform=from_origin(w, nth, d, d)) as dst:
        dst.write(np.round(rgb).astype(np.uint8))
    assert imagery.has_data(site, site.imagery_sources[0])
    pic = imagery.resample(site, "ortho", 0.0, 0.0, 600.0, 3.0)
    assert pic.valid.all() and pic.attribution == "Mine"
    E, N = np.meshgrid(pic.east_m, pic.north_m)
    lat_p, lon_p, _ = geometry.enu_to_geodetic(E, N, 0.0, GeoPoint(LAT0, LON0, 0.0))
    want_r = 20 + (lon_p - w) / (n * d) * 200
    want_g = 20 + (lat_p - (nth - n * d)) / (n * d) * 200
    assert np.max(np.abs(pic.rgb[..., 0] - want_r)) < 1.0 and np.max(np.abs(pic.rgb[..., 1] - want_g)) < 1.0


# --- hillshade -----------------------------------------------------------------------------------------


def test_horn_hillshade_of_a_plane_is_the_lambert_cosine():
    a, b = 0.3, -0.2  # dz/dx, dz/dy
    x, y = np.meshgrid(np.arange(20) * 2.0, np.arange(15) * 2.0)
    shade = imagery.horn_hillshade(a * x + b * y, 2.0, 2.0)
    az, alt = math.radians(315.0), math.radians(45.0)
    light = np.array([math.cos(alt) * math.sin(az), math.cos(alt) * math.cos(az), math.sin(alt)])
    normal = np.array([-a, -b, 1.0]) / math.sqrt(a * a + b * b + 1.0)
    assert shade[1:-1, 1:-1] == pytest.approx(np.full((13, 18), normal @ light), abs=1e-12)


def test_hillshade_from_the_site_elevation(site):
    dem = terrain.Dem.from_site(site, ["plane"])
    with prefetch.offline():
        pic = imagery.hillshade(dem, site, 0.0, 0.0, 1000.0, 2.0)
    assert pic.rgb.shape == (500, 500, 3) and pic.name == "hillshade"
    # No elevation data east of LON0 + 0.005 (about 445 m): invalid there, valid to the west.
    assert pic.valid[:, :150].all() and not pic.valid[:, -20:].any()
    # The plane rises to the east (0.10) and south (-0.05 per meter north): its Lambert cosine.
    az, alt = math.radians(315.0), math.radians(45.0)
    n = np.array([-0.10, 0.05, 1.0]) / math.sqrt(0.01 + 0.0025 + 1.0)
    want = 255.0 * (n @ np.array([math.cos(alt) * math.sin(az), math.cos(alt) * math.cos(az), math.sin(alt)]))
    assert np.median(pic.rgb[100:400, 20:150, 0]) == pytest.approx(want, abs=2.0)
