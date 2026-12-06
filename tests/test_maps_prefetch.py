"""Tests for uavrt_sim/maps/prefetch.py: download once, then run with no network. Owned by task w2-1.

The site uses a Copernicus GLO-30 source. The real download is replaced by one that writes a
synthetic tile (a GeoTIFF laid out as GLO-30 tiles are, at a coarser post spacing), so the test is
offline, and counts how often it is called. After the prefetch, socket connections are made to fail
and a volume must still run.
"""

from __future__ import annotations

import socket
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from uavrt_sim.maps import prefetch, volume
from uavrt_sim.models import terrain
from uavrt_sim.models.link import Link
from uavrt_sim.models.scenario import load_scenario

LAT0, LON0 = 54.5, -2.5
TILE = terrain.glo30_tile_id(54, -3)
REAL_DOWNLOAD = terrain._download  # kept before any test replaces it


def write_tile(dest: Path) -> None:
    """A 1 by 1 degree tile named like GLO-30's N54 W003: posts from 54 + dy to 55 north and from
    3 west to one spacing short of 2 west (terrain.py's description of the layout), 6 arc seconds."""
    d = 6.0 / 3600.0
    n = round(1.0 / d)
    lat = 55.0 - np.arange(n) * d
    lon = -3.0 + np.arange(n) * d
    LON, LAT = np.meshgrid(lon, lat)
    z = 80.0 + 2000.0 * (LAT - 54.5) + 500.0 * (LON + 2.5)  # a plane tilting up to the north-east
    dest.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(dest, "w", driver="GTiff", width=n, height=n, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(-3.0 - d / 2, 55.0 + d / 2, d, d)) as dst:
        dst.write(z.astype("float32"), 1)


def write_files(root: Path) -> Path:
    site = root / "site.yaml"
    site.write_text(
        "name: glo-test\n"
        f"reference: {{lat_deg: {LAT0}, lon_deg: {LON0}}}\n"
        f"bounds: {{south_deg: {LAT0 - 0.02}, north_deg: {LAT0 + 0.02}, west_deg: {LON0 - 0.03}, east_deg: {LON0 + 0.03}}}\n"
        "elevation_sources:\n"
        "  - {name: glo30, type: copernicus_glo30, vertical_datum: egm2008, surface: surface}\n"
        "default_elevation: [glo30]\n"
        "ground_type: wet_ground\n"
    )
    sc = root / "scenario.yaml"
    sc.write_text(
        "name: glo-test\nseed: 1\nsite: site.yaml\n"
        f"tags:\n  - {{id: t, lat_deg: {LAT0 + 0.001}, lon_deg: {LON0 + 0.001}, height_agl_m: 0.05, frequency_hz: 150.0e6, eirp_dbm: -20}}\n"
        "receiver:\n  type: hf_plus\n  noise_floor_dbm_per_hz: -160\n"
        "  antenna: {pattern: half_wave_dipole, mount: hanging, height_below_drone_m: 4.6}\n"
    )
    return sc


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("UAVRT_SIM_DATA", str(tmp_path / "data"))
    calls = []

    def fake_download(url, dest):
        calls.append(url)
        if url.endswith("/tileList.txt"):  # the bucket's list of tiles, fetched before a missing tile
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            Path(dest).write_text(f"{TILE}\n")
        elif url.endswith(f"{TILE}/{TILE}.tif"):
            write_tile(Path(dest))
        else:
            raise terrain.ElevationDataError(f"unexpected download {url}")

    monkeypatch.setattr(terrain, "_download", fake_download)
    return write_files(tmp_path), calls, tmp_path


def _block_sockets(monkeypatch):
    def fail(*_a, **_k):
        raise OSError("network blocked by the test")

    monkeypatch.setattr(socket.socket, "connect", fail)
    monkeypatch.setattr(socket, "create_connection", fail)
    monkeypatch.setattr(socket, "getaddrinfo", fail)


def test_volume_runs_offline_after_prefetch(setup, monkeypatch):
    scenario_path, calls, tmp_path = setup
    result = prefetch.prefetch(scenario_path)
    assert len(calls) == 2 and calls[0].endswith("tileList.txt") and calls[1].endswith(f"{TILE}.tif")
    tile = tmp_path / "data" / "glo-test" / "glo30" / f"{TILE}.tif"
    assert [f.path for f in result.elevation_files] == [tile.resolve()]
    assert result.elevation_files[0].fetched_now and result.elevation_files[0].size_bytes == tile.stat().st_size
    assert result.offline_check.startswith("passed")
    assert "glo-test" in "\n".join(result.lines())

    # A second prefetch fetches nothing.
    again = prefetch.prefetch(scenario_path)
    assert len(calls) == 2 and not again.elevation_files[0].fetched_now

    # With sockets failing and downloads refused, a volume still runs from what is on disk.
    _block_sockets(monkeypatch)
    monkeypatch.setattr(terrain, "_download", lambda url, dest: (_ for _ in ()).throw(AssertionError(f"download of {url}")))
    sc = load_scenario(scenario_path)
    ds = volume.compute_volume(sc, spacing_m=200.0, heights_agl_m=(30.0,), extent_m=1000.0, link_model=Link(sc))
    assert np.isfinite(ds["received_power_dbm"].values).sum() > 20
    assert ds.attrs["points_not_evaluated"] == 0


def test_without_prefetch_offline_open_fails(setup):
    """The blocker works: with nothing on disk, opening the site offline cannot download."""
    scenario_path, _calls, tmp_path = setup
    with prefetch.offline():
        with pytest.raises(OSError):
            socket.create_connection(("example.com", 80))
        with pytest.raises(OSError):
            urllib.request.urlopen("https://example.com", timeout=5)
        # The real download (not the test's stand-in) fails, and leaves nothing behind.
        with pytest.raises(terrain.ElevationDataError):
            REAL_DOWNLOAD("https://copernicus-dem-30m.s3.amazonaws.com/tileList.txt", tmp_path / "x.txt")
    assert not (tmp_path / "x.txt").exists()
    # And the network is back afterwards: offline() restores what it replaced.
    assert socket.create_connection is not None and socket.getaddrinfo.__name__ == "getaddrinfo"


def test_site_file_prefetches_every_source(setup):
    scenario_path, calls, _tmp = setup
    site, names, sc = prefetch.load_target(scenario_path.parent / "site.yaml")
    assert sc is None and names == ("glo30",) and site.name == "glo-test"
    site2, names2, sc2 = prefetch.load_target(scenario_path)
    assert sc2 is not None and names2 == ("glo30",)
