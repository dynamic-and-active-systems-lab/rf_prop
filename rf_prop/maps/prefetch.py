"""Download everything a site needs, then prove it opens with the network switched off.

The downloads are terrain.ensure_dem's: GLO-30 tiles into the site's data folder, and the PROJ
grids that convert each source's heights to EGM2008 (and its positions to WGS84) into PROJ's user
data folder. This module adds the bookkeeping (what was fetched, its size, where it lives) and the
check: with PROJ's network access off and every socket connection refused, the elevation data is
opened again and, for a scenario, one far-model link evaluation is run.

Imagery (task rp1-3): the tiles of each of the site's xyz_tiles imagery sources that cover its
bounds are fetched too (rf_prop/imagery.py) and read back with the network blocked. A source whose
API key is not in the environment is skipped with a message; the elevation data is still fetched.
"""

from __future__ import annotations

import contextlib
import glob
import logging
import math
import socket
from dataclasses import dataclass, field
from pathlib import Path

import pyproj
import pyproj.network
import rasterio
import yaml
from pyproj import CRS, Transformer

from .. import geometry, imagery, terrain
from ..link import Link
from ..scenario import ScenarioSpec, SiteSpec, elevation_order, load_scenario, load_site
from ..types import GeoPoint
from . import provenance

log = logging.getLogger(__name__)


class NetworkBlocked(OSError):
    """Raised by a socket connection attempted inside offline()."""


@contextlib.contextmanager
def offline():
    """Refuse every network connection inside the block: PROJ's own network access is turned off,
    and Python's socket connections and name lookups raise NetworkBlocked."""

    def refuse(*_a, **_k):
        raise NetworkBlocked("network access is blocked (rf_prop.maps.prefetch.offline)")

    was_enabled = pyproj.network.is_network_enabled()
    saved = (socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo)
    pyproj.network.set_network_enabled(False)
    socket.socket.connect = refuse  # type: ignore[method-assign]
    socket.socket.connect_ex = refuse  # type: ignore[method-assign]
    socket.create_connection = refuse  # type: ignore[assignment]
    socket.getaddrinfo = refuse  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo = saved  # type: ignore[method-assign]
        pyproj.network.set_network_enabled(was_enabled)


@dataclass
class FileInfo:
    path: Path
    size_bytes: int
    fetched_now: bool


@dataclass
class PrefetchResult:
    site: str
    sources: tuple[str, ...]
    elevation_files: list[FileInfo] = field(default_factory=list)
    proj_grids: list[FileInfo] = field(default_factory=list)
    proj_folder: Path | None = None
    offline_check: str = ""
    imagery: list[str] = field(default_factory=list)
    imagery_check: list[str] = field(default_factory=list)

    def lines(self) -> list[str]:
        out = [f"site {self.site}: elevation sources {', '.join(self.sources)}"]
        fetched = [f for f in self.elevation_files + self.proj_grids if f.fetched_now]
        total = sum(f.size_bytes for f in self.elevation_files + self.proj_grids)
        out.append(f"{len(fetched)} file(s) downloaded now ({_mb(sum(f.size_bytes for f in fetched))}); "
                   f"{len(self.elevation_files) + len(self.proj_grids)} needed in all ({_mb(total)})")
        out.append("elevation files:")
        out += [f"  {'fetched ' if f.fetched_now else 'had     '} {_mb(f.size_bytes):>10}  {f.path}" for f in self.elevation_files]
        out.append(f"PROJ grids (in {self.proj_folder}):" if self.proj_grids else "PROJ grids: none needed")
        out += [f"  {'fetched ' if f.fetched_now else 'had     '} {_mb(f.size_bytes):>10}  {f.path}" for f in self.proj_grids]
        out.append(f"offline check: {self.offline_check}")
        if self.imagery or self.imagery_check:
            out.append("imagery:")
            out += self.imagery
            out.append("imagery offline check:")
            out += self.imagery_check
        return out


def _mb(n: int) -> str:
    return f"{n / 1e6:.1f} MB"


def load_target(path: str | Path, scenario_loader=None) -> tuple[SiteSpec, tuple[str, ...], ScenarioSpec | None]:
    """A scenario file gives its site and its elevation order; a site file gives every source it lists.

    A file with a "site" key is a scenario. scenario_loader reads it (default load_scenario);
    projects with their own scenario format pass theirs.
    """
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        top = yaml.safe_load(f)
    if isinstance(top, dict) and "site" in top:
        sc = (scenario_loader or load_scenario)(path)
        return sc.site, tuple(elevation_order(sc)), sc
    site = load_site(path)
    return site, tuple(s.name for s in site.elevation_sources), None


def _snapshot(folders: list[Path]) -> dict[Path, tuple[int, float]]:
    seen = {}
    for folder in folders:
        if folder.is_dir():
            for p in folder.rglob("*"):
                if p.is_file():
                    st = p.stat()
                    seen[p.resolve()] = (st.st_size, st.st_mtime)
    return seen


def _proj_grids_needed(site: SiteSpec, names: tuple[str, ...]) -> list[str]:
    """Short names of the PROJ grids the best transformations of these sources use.

    Mirrors the transformations terrain.py builds (source CRS, with its vertical datum, to WGS84 +
    EGM2008 height, EPSG:9518; WGS84 to the source's horizontal CRS) using public pyproj calls.
    """
    by_name = {s.name: s for s in site.elevation_sources}
    grids: list[str] = []
    target = CRS.from_epsg(9518)
    for n in names:
        spec = by_name[n]
        horizontals: list[CRS] = []
        if spec.type == "copernicus_glo30":
            horizontals.append(CRS.from_epsg(4326))
        else:
            for p in sorted(Path(x) for x in glob.glob(str(spec.path))):
                with rasterio.open(p) as ds:
                    crs = CRS.from_user_input(ds.crs)
                h = crs.sub_crs_list[0] if crs.is_compound else crs
                if not any(h.equals(c) for c in horizontals):
                    horizontals.append(h)
        for h in horizontals:
            pairs = [(CRS.from_epsg(4326), h)]
            if spec.vertical_datum != "egm2008":
                v = CRS.from_epsg(terrain.VERTICAL_CRS_EPSG[spec.vertical_datum])
                pairs.append((pyproj.crs.CompoundCRS(f"{h.name} + {v.name}", [h, v]), target))
            for src, tgt in pairs:
                if src.equals(tgt):
                    continue
                t = Transformer.from_crs(src, tgt, always_xy=True, only_best=True)
                for op in [t] + list(t.operations or []):
                    for g in getattr(op, "grids", []) or []:
                        if g.short_name and g.short_name not in grids:
                            grids.append(g.short_name)
    return grids


def check_offline(site: SiteSpec, names: tuple[str, ...], scenario: ScenarioSpec | None) -> str:
    """Open the sources with the network blocked; for a scenario, run one far-model evaluation.

    Raises whatever opening raises (NetworkBlocked, ElevationDataError, FileNotFoundError) if
    something is missing.
    """
    with offline():
        dem = terrain.Dem.from_site(site, names)
        ref = site.reference
        h = float(dem.elevation_amsl_m(ref.lat_deg, ref.lon_deg))
        msg = f"passed: opened {', '.join(names)} with the network blocked; ground at the reference point {h:.1f} m"
        if scenario is not None:
            lk = Link(scenario, dem=dem)
            tag = scenario.transmitters[0]
            # 400 m north-east of the first transmitter, 60 m up: inside the blend, so both models run.
            d = 400.0
            lat, lon, _ = geometry.enu_to_geodetic(d * math.sin(math.pi / 4), d * math.cos(math.pi / 4), 0.0,
                                                   GeoPoint(tag.position.lat_deg, tag.position.lon_deg, 0.0))
            g = float(dem.elevation_amsl_m(lat, lon))
            r = lk.received_power(tag, GeoPoint(float(lat), float(lon), g + 60.0 + scenario.receiver.antenna.height_below_platform_m),
                                  provenance.LEVEL_NORTH)
            msg += (f"; link model ran for transmitter {tag.id} at 400 m and 60 m up: {r.received_power_dbm:.1f} dBm "
                    f"(far-model weight {r.blend_weight:.2f})")
    return msg


def prefetch(path: str | Path, scenario_loader=None) -> PrefetchResult:
    """Download what the scenario's or site's elevation sources need, then check it offline."""
    site, names, scenario = load_target(path, scenario_loader)
    proj_folder = Path(pyproj.datadir.get_user_data_dir(create=True)).resolve()
    folders = [p for p in (site.data_folder, proj_folder) if p is not None]
    before = _snapshot(folders)
    files = terrain.ensure_dem(site, names)
    after = _snapshot(folders)
    result = PrefetchResult(site=site.name, sources=names, proj_folder=proj_folder)
    for p in files:
        rp = Path(p).resolve()
        size = after.get(rp, (rp.stat().st_size, 0))[0]
        result.elevation_files.append(FileInfo(rp, size, rp not in before or before[rp] != after.get(rp)))
    for g in _proj_grids_needed(site, names):
        gp = (proj_folder / g).resolve()
        if gp.is_file():
            result.proj_grids.append(FileInfo(gp, gp.stat().st_size, gp not in before or before[gp] != after.get(gp)))
        else:
            # A grid that ships with PROJ itself, or one PROJ finds elsewhere on its search path.
            found = pyproj.datadir.get_data_dir()
            result.proj_grids.append(FileInfo(Path(found) / g, 0, False))
    result.offline_check = check_offline(site, names, scenario)
    result.imagery = prefetch_imagery(site)
    result.imagery_check = imagery.check_offline(site) if site.imagery_sources else []
    return result


def prefetch_imagery(site: SiteSpec) -> list[str]:
    """Fetch the site's tile imagery; one line per source saying what is on disk."""
    lines = []
    for src in site.imagery_sources:
        if src.type == "file":
            n = len(imagery.file_paths(src))
            lines.append(f"  {src.name}: file source, {n} file(s) matching {src.path}" if n else
                         f"  {src.name}: file source, no file matches {src.path} (put the imagery there)")
            continue
        try:
            lines.append(imagery.download_tiles(site, src).line())
        except imagery.ImageryError as e:
            log.warning("imagery %s not fetched: %s", src.name, e)
            lines.append(f"  {src.name}: not fetched: {e}")
    return lines
