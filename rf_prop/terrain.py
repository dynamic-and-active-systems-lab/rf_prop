"""Elevation data and terrain profiles. Owned by task w1-1.

A site offers one or more elevation sources (scenario.ElevationSource): Copernicus GLO-30,
downloaded on demand, and any local files such as national lidar models. The caller picks which
to use and in what priority order; each point takes its height from the first chosen source that
covers it. All heights are converted to EGM2008 when read (docs/INTERFACES.md section 2).
Downloaded GLO-30 tiles are cached in the site's data folder, <SiteSpec.data_folder>/glo30/
(scenario.data_dir(), outside the repository, docs/INTERFACES.md section 7). A SiteSpec built
without a data folder, as tests do, caches them in <SiteSpec.folder>/dem/ instead.

Local files: a "file" source's path is one GeoTIFF or a glob pattern (Python's glob module) such
as <data folder>/ea_lidar_dtm_1m/*.tif, because national lidar comes as tiles. Every matching
file is read as part of the one source. Files are taken in order of their full paths. Files that
share a grid (the same horizontal CRS and post spacing, with post positions differing by whole
posts) are mosaicked onto one grid, so interpolation is exact across the edges between them;
where they overlap, the first file's posts are kept unless they hold no data. Files that do not
share a grid with any earlier file form a grid of their own, and the grids are looked up one
after another, in order of their first file. A point between two such grids is covered only if
one of them has all four surrounding posts.

Copernicus GLO-30 on AWS open data (checked 2026-12-06):
- Bucket: s3://copernicus-dem-30m (region eu-central-1), read anonymously over HTTPS at
  https://copernicus-dem-30m.s3.amazonaws.com/. Documentation:
  https://copernicus-dem-30m.s3.amazonaws.com/readme.html and the AWS registry entry
  https://registry.opendata.aws/copernicus-dem/.
- Tiles are 1 by 1 degree cloud-optimized GeoTIFFs, one per folder:
  Copernicus_DSM_COG_10_<N|S><lat:02d>_00_<E|W><lon:03d>_00_DEM/<same name>.tif, where "10" is
  the readme's resolution code for GLO-30 and lat, lon name the tile's south-west corner (whole
  degrees; S and W are negative). The readme says the shared south
  row and east column of the original tiles were removed, so a tile named N54 W003 holds posts
  from 54 deg + one spacing to 55 deg north and from 3 deg west to one spacing short of 2 deg west,
  and neighboring tiles share no posts. tileList.txt in the bucket lists every tile; ocean tiles
  do not exist.
- Post spacing is 1 arc second in latitude everywhere; in longitude it is 1, 1.5, 2, 3, 5 or 10
  arc seconds in the latitude bands 0-50, 50-60, 60-70, 70-80, 80-85 and 85-90 degrees (readme,
  table "GLO-30 Public"). This module reads each tile's own geotransform and never assumes it.
- Heights: EGM2008 geoid, meters, float32. It is a surface model (buildings and trees included).
- License: free of charge for the general public under the Copernicus DEM licence,
  https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM
  (linked from the AWS registry entry), which requires attribution in published work.

Heights on one datum: a source whose vertical_datum is not EGM2008 is converted point by point
with PROJ (through pyproj), from the source's own horizontal CRS plus its vertical CRS to
"WGS 84 + EGM2008 height" (EPSG:9518), using the transformation PROJ ranks best, which uses the
national geoid grid and the EGM2008 grid. Those grids come from PROJ's content delivery network
(https://cdn.proj.org) and are saved in PROJ's user data folder (pyproj.datadir.get_user_data_dir()),
where any later run finds them without the network. If a grid cannot be obtained, opening the
source fails with ElevationDataError; there is no fallback to a constant offset.

Interpolation: bilinear between the four surrounding grid posts, in the source's own grid
coordinates (W. H. Press et al., "Numerical Recipes in C", 2nd edition, Cambridge, 1992,
section 3.6, equation 3.6.5). A point is covered by a source only if all four posts hold data. Each source is
read for the site's bounds plus a margin of about 1 km (_MARGIN_M); points outside that are not
covered.
"""

from __future__ import annotations

import glob
import logging
import math
import urllib.error
import urllib.request
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyproj
import rasterio
import rasterio.errors
import rasterio.io
import rasterio.warp
import rasterio.windows
from numpy.typing import ArrayLike
from pyproj import CRS, Geod, Transformer
from pyproj.crs import CompoundCRS
from pyproj.exceptions import ProjError
from pyproj.transformer import TransformerGroup
from rasterio.enums import MaskFlags

from .scenario import ElevationSource, SiteSpec
from .types import ClutterSpec, FloatArray, TerrainProfile

log = logging.getLogger(__name__)

GLO30_BASE_URL = "https://copernicus-dem-30m.s3.amazonaws.com"
GLO30_TILE_LIST = "copernicus_glo30_tileList.txt"  # cached copy of the bucket's tileList.txt
_DOWNLOAD_TIMEOUT_S = 120.0
_USER_AGENT = "rf_prop terrain module"

# How far beyond the site's bounds each source is read and downloaded, meters.
_MARGIN_M = 1000.0
# Meters per degree of latitude, rounded down, used only to turn _MARGIN_M into degrees.
_M_PER_DEG_LAT = 110_000.0

# Vertical CRS of each scenario.VERTICAL_DATUMS entry (EPSG registry, https://epsg.org):
# 3855 EGM2008 height; 5701 ODN height (UK Ordnance Datum Newlyn); 7839 NZVD2016 height;
# 5703 NAVD88 height.
VERTICAL_CRS_EPSG = {"egm2008": 3855, "odn": 5701, "nzvd2016": 7839, "navd88": 5703}
# WGS 84 + EGM2008 height, the frame every height is converted to.
_TARGET_EPSG = 9518

# Where to get a missing local file, by the datum it declares.
_WHERE_TO_GET = {
    "odn": "England: Environment Agency LIDAR Composite DTM 1m, "
    "https://environment.data.gov.uk/survey (Open Government Licence v3)",
    "nzvd2016": "New Zealand: LINZ 1 m lidar DEM, https://data.linz.govt.nz or the "
    "nz-elevation bucket on AWS open data (CC BY 4.0)",
    "navd88": "United States: USGS 3DEP 1 m DEM, https://apps.nationalmap.gov/downloader/ (public domain)",
    "egm2008": "the provider named in the site file",
}

_GEOD = Geod(ellps="WGS84")


class ElevationDataError(RuntimeError):
    """Elevation data or a datum grid could not be obtained or read. The message says which."""


class OutsideTerrainError(ValueError):
    """A position is not covered by any chosen elevation source (docs/INTERFACES.md section 14).

    A subclass of ValueError, so handlers written before it existed still catch it. The message
    gives how many positions are not covered and the first of them.
    """


# --- small helpers -------------------------------------------------------------------------------


def _source_by_name(site: SiteSpec, name: str) -> ElevationSource:
    for s in site.elevation_sources:
        if s.name == name:
            return s
    raise ValueError(
        f"source_names: site {site.name!r} has no elevation source {name!r}; "
        f"it offers {[s.name for s in site.elevation_sources]}"
    )


def _check_names(site: SiteSpec, source_names: Sequence[str]) -> list[ElevationSource]:
    if isinstance(source_names, str):
        raise ValueError("source_names: give a list of names, not one string")
    if len(source_names) == 0:
        raise ValueError("source_names: give at least one elevation source")
    if len(set(source_names)) != len(source_names):
        raise ValueError(f"source_names: a source is listed twice in {list(source_names)}")
    return [_source_by_name(site, n) for n in source_names]


def _read_bounds(site: SiteSpec) -> tuple[float, float, float, float]:
    """(south, north, west, east) in degrees: the site's bounds plus _MARGIN_M."""
    b = site.bounds
    dlat = _MARGIN_M / _M_PER_DEG_LAT
    coslat = max(math.cos(math.radians(max(abs(b.south_deg), abs(b.north_deg)))), 0.01)
    dlon = dlat / coslat
    return (max(b.south_deg - dlat, -90.0), min(b.north_deg + dlat, 90.0), b.west_deg - dlon, b.east_deg + dlon)


def _glo30_folder(site: SiteSpec) -> Path:
    """Where GLO-30 tiles are cached: <data folder>/glo30/, or <site folder>/dem/ for a site
    built without a data folder."""
    if site.data_folder is not None:
        return Path(site.data_folder) / "glo30"
    return Path(site.folder) / "dem"


_GLOB_CHARS = "*?["


def _is_pattern(path: Path) -> bool:
    return any(c in str(path) for c in _GLOB_CHARS)


def _file_paths(spec: ElevationSource, site: SiteSpec) -> list[Path]:
    """The files of a "file" source: its path, or every file its glob pattern matches, sorted.

    Raises FileNotFoundError naming the file, or the folder and pattern, and where to get the data.
    """
    path = Path(spec.path)  # type: ignore[arg-type]
    where_to_get = (
        f"It is fetched by hand; for this datum ({spec.vertical_datum}) the usual source is "
        f"{_WHERE_TO_GET[spec.vertical_datum]}. The files must cover lat {site.bounds.south_deg} to "
        f"{site.bounds.north_deg}, lon {site.bounds.west_deg} to {site.bounds.east_deg}, plus about "
        f"{_MARGIN_M:.0f} m."
    )
    if not _is_pattern(path):
        if not path.is_file():
            raise FileNotFoundError(
                f"elevation source {spec.name!r} of site {site.name!r} needs the file {path}, which is not there. "
                f"{where_to_get}"
            )
        return [path]
    folder = path
    while _is_pattern(folder):
        folder = folder.parent
    found = sorted(Path(p) for p in glob.glob(str(path)))
    found = [p for p in found if p.is_file()]
    if not found:
        raise FileNotFoundError(
            f"elevation source {spec.name!r} of site {site.name!r}: no file in the folder {folder} matches "
            f"the pattern {str(path.relative_to(folder))!r} (full pattern {path}). {where_to_get}"
        )
    return found


def _download(url: str, dest: Path) -> None:
    """Fetch url to dest through a temporary file, so an interrupted download leaves nothing."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    log.info("downloading %s", url)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=_DOWNLOAD_TIMEOUT_S) as r, open(part, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    except (urllib.error.URLError, OSError) as e:
        part.unlink(missing_ok=True)
        raise ElevationDataError(f"could not download {url} to {dest}: {e}") from e
    part.replace(dest)


# --- Copernicus GLO-30 tiles ---------------------------------------------------------------------


def glo30_tile_id(lat_floor: int, lon_floor: int) -> str:
    """Bucket name of the GLO-30 tile whose south-west corner is (lat_floor, lon_floor) degrees."""
    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lon_floor >= 0 else "W"
    return f"Copernicus_DSM_COG_10_{ns}{abs(lat_floor):02d}_00_{ew}{abs(lon_floor):03d}_00_DEM"


def _glo30_tiles_needed(south: float, north: float, west: float, east: float) -> list[tuple[int, int]]:
    """Tiles holding any post a bilinear lookup inside these bounds might need.

    A tile named by latitude L holds post latitudes in (L, L + 1]; one named by longitude M holds
    post longitudes in [M, M + 1). One extra post of reach (at most 10 arc seconds) on every side
    covers the neighbors a point near the bounds needs.
    """
    reach = 10.0 / 3600.0
    lats = range(math.ceil(south - reach) - 1, math.ceil(north + reach))
    lons = range(math.floor(west - reach), math.floor(east + reach) + 1)
    tiles = []
    for la in lats:
        for lo in lons:
            lo_wrapped = (lo + 180) % 360 - 180
            tiles.append((la, lo_wrapped))
    return tiles


def _glo30_tile_list(folder: Path) -> set[str]:
    path = folder / GLO30_TILE_LIST
    if not path.exists():
        _download(f"{GLO30_BASE_URL}/tileList.txt", path)
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def _ensure_glo30(site: SiteSpec) -> list[Path]:
    folder = _glo30_folder(site)
    paths = []
    tile_list: set[str] | None = None
    for la, lo in _glo30_tiles_needed(*_read_bounds(site)):
        tid = glo30_tile_id(la, lo)
        dest = folder / f"{tid}.tif"
        if dest.exists():
            paths.append(dest)
            continue
        if tile_list is None:
            tile_list = _glo30_tile_list(folder)
        if tid not in tile_list:
            log.warning("GLO-30 has no tile %s (open ocean, or not released); points there are not covered", tid)
            continue
        _download(f"{GLO30_BASE_URL}/{tid}/{tid}.tif", dest)
        try:
            with rasterio.open(dest) as ds:
                ds.read(1, window=rasterio.windows.Window(0, 0, 1, 1))
        except rasterio.errors.RasterioError as e:
            dest.unlink(missing_ok=True)
            raise ElevationDataError(f"downloaded GLO-30 tile {dest} is not a readable GeoTIFF: {e}") from e
        paths.append(dest)
    return paths


# --- datum and projection transformations ----------------------------------------------------------


def _ensure_best_transformation(src: CRS, tgt: CRS) -> None:
    """Download any PROJ grid the best transformation from src to tgt needs and does not have."""
    with warnings.catch_warnings():
        # pyproj warns that the best transformation is missing a grid: that is what we check next.
        warnings.simplefilter("ignore", UserWarning)
        group = TransformerGroup(src, tgt, always_xy=True)
    if group.best_available or not group.unavailable_operations:
        return
    op = group.unavailable_operations[0]
    folder = Path(pyproj.datadir.get_user_data_dir(create=True))
    fetched = False
    for grid in op.grids:
        if grid.available:
            continue
        if not grid.url or not grid.direct_download:
            raise ElevationDataError(
                f"transformation {op.name!r} needs grid {grid.short_name!r}, which PROJ cannot download directly"
            )
        _download(grid.url, folder / grid.short_name)
        fetched = True
    if fetched:
        # PROJ remembers missing grids for the life of a context; resetting the data folder makes
        # pyproj start fresh contexts that see the new files.
        pyproj.datadir.set_data_dir(pyproj.datadir.get_data_dir())


def _best_transformer(src: CRS, tgt: CRS, what: str) -> Transformer:
    _ensure_best_transformation(src, tgt)
    try:
        t = Transformer.from_crs(src, tgt, always_xy=True, only_best=True)
    except ProjError as e:
        raise ElevationDataError(f"{what}: the best transformation from {src.name} to {tgt.name} is unavailable: {e}") from e
    log.info("%s: %s (accuracy %s m)", what, t.description, t.accuracy)
    return t


def _split_crs(crs: CRS) -> tuple[CRS, CRS | None]:
    """(horizontal CRS, vertical CRS or None) of a possibly compound CRS."""
    if crs.is_compound:
        subs = crs.sub_crs_list
        return subs[0], subs[1] if len(subs) > 1 else None
    return crs, None


def _height_transformer(horizontal: CRS, source: ElevationSource) -> Transformer | None:
    """(x, y, height on the source's datum) in the source's CRS to (lon, lat, EGM2008 height)."""
    if source.vertical_datum == "egm2008":
        return None  # already on the target datum; heights do not depend on the ellipsoid
    vertical = CRS.from_epsg(VERTICAL_CRS_EPSG[source.vertical_datum])
    compound = CompoundCRS(f"{horizontal.name} + {vertical.name}", [horizontal, vertical])
    return _best_transformer(
        compound, CRS.from_epsg(_TARGET_EPSG), f"elevation source {source.name!r}: {source.vertical_datum} to EGM2008"
    )


def _horizontal_transformer(horizontal: CRS, source: ElevationSource) -> Transformer | None:
    """WGS84 (lon, lat) to the source's horizontal CRS, or None when it is plain WGS84 degrees."""
    if horizontal.equals(CRS.from_epsg(4326), ignore_axis_order=True):
        return None
    return _best_transformer(CRS.from_epsg(4326), horizontal, f"elevation source {source.name!r}: WGS84 to {horizontal.name}")


# --- grids ---------------------------------------------------------------------------------------


@dataclass
class _Grid:
    """A regular grid of posts in some 2-D coordinate system.

    values[r, c] is the height at x = x0 + c * dx, y = y0 + r * dy (post centers). NaN means no
    data. dy is negative for the usual north-up raster.
    """

    values: np.ndarray
    x0: float
    y0: float
    dx: float
    dy: float

    @property
    def shape(self) -> tuple[int, int]:
        return self.values.shape  # type: ignore[return-value]

    def _frac(self, x: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray, np.ndarray]:
        nr, nc = self.shape
        fc = (x - self.x0) / self.dx
        fr = (y - self.y0) / self.dy
        eps = 1e-9  # tolerance in post units, for points that sit on the outer posts
        inside = (fc >= -eps) & (fc <= nc - 1 + eps) & (fr >= -eps) & (fr <= nr - 1 + eps)
        return np.clip(fc, 0, nc - 1), np.clip(fr, 0, nr - 1), inside

    def sample(self, x: FloatArray, y: FloatArray) -> tuple[FloatArray, np.ndarray]:
        """Bilinear interpolation (Numerical Recipes in C, 2nd ed., eq. 3.6.5). Returns (values, covered)."""
        nr, nc = self.shape
        if nr < 2 or nc < 2:
            return np.full(x.shape, np.nan), np.zeros(x.shape, bool)
        fc, fr, inside = self._frac(x, y)
        c0 = np.minimum(np.floor(fc).astype(np.intp), nc - 2)
        r0 = np.minimum(np.floor(fr).astype(np.intp), nr - 2)
        t = fc - c0
        u = fr - r0
        z = self.values
        z00 = z[r0, c0].astype(np.float64)
        z01 = z[r0, c0 + 1].astype(np.float64)
        z10 = z[r0 + 1, c0].astype(np.float64)
        z11 = z[r0 + 1, c0 + 1].astype(np.float64)
        v = (1 - t) * (1 - u) * z00 + t * (1 - u) * z01 + (1 - t) * u * z10 + t * u * z11
        ok = inside & np.isfinite(v)
        return np.where(ok, v, np.nan), ok

    def sample_row(self, row: int, x: FloatArray) -> tuple[FloatArray, np.ndarray]:
        """Linear interpolation along one row of posts. Returns (values, covered)."""
        nc = self.shape[1]
        fc = (x - self.x0) / self.dx
        inside = (fc >= -1e-9) & (fc <= nc - 1 + 1e-9)
        fc = np.clip(fc, 0, nc - 1)
        c0 = np.minimum(np.floor(fc).astype(np.intp), max(nc - 2, 0))
        c1 = np.minimum(c0 + 1, nc - 1)
        t = fc - c0
        z = self.values[row]
        v = (1 - t) * z[c0].astype(np.float64) + t * z[c1].astype(np.float64)
        ok = inside & np.isfinite(v)
        return np.where(ok, v, np.nan), ok


def _seam_sample(upper: _Grid, lower: _Grid, x: FloatArray, y: FloatArray) -> tuple[FloatArray, np.ndarray]:
    """Points between the bottom row of one latitude band and the top row of the band below.

    GLO-30 changes its longitude spacing at 50, 60, 70, 80 and 85 degrees, so the posts on either
    side of such a latitude do not form one grid. Between the two rows, interpolate each row
    linearly in longitude along its own posts, then linearly in latitude between the rows: the
    same two linear steps as bilinear interpolation, taken on two different rows of posts.
    """
    y_top = upper.y0 + (upper.shape[0] - 1) * upper.dy  # southernmost row of the upper band
    y_bot = lower.y0  # northernmost row of the lower band
    between = (y <= y_top) & (y >= y_bot) & (y_top > y_bot)
    vu, oku = upper.sample_row(upper.shape[0] - 1, x)
    vl, okl = lower.sample_row(0, x)
    w = np.where(between, (y - y_bot) / np.where(y_top > y_bot, y_top - y_bot, 1.0), 0.0)
    v = (1 - w) * vl + w * vu
    ok = between & oku & okl
    return np.where(ok, v, np.nan), ok


@dataclass
class _Part:
    """Grid pieces in one coordinate system, plus how to reach them from WGS84 and EGM2008."""

    pieces: list[_Grid]
    to_xy: Transformer | None  # WGS84 lon, lat to the pieces' x, y; None if they are lon, lat
    to_egm: Transformer | None  # x, y, height to lon, lat, EGM2008 height; None if already EGM2008
    seams: list[tuple[int, int]] = field(default_factory=list)  # (upper, lower) piece indices

    def sample(self, lat: FloatArray, lon: FloatArray, spec: ElevationSource) -> tuple[FloatArray, np.ndarray]:
        """EGM2008 heights and a covered mask, for 1-D arrays of points."""
        out = np.full(lat.shape, np.nan)
        ok = np.zeros(lat.shape, bool)
        if not self.pieces or lat.size == 0:
            return out, ok
        if self.to_xy is None:
            x, y = lon, lat
        else:
            x, y = (np.asarray(a, dtype=np.float64) for a in self.to_xy.transform(lon, lat))
            if not np.all(np.isfinite(x) & np.isfinite(y)):
                bad = ~(np.isfinite(x) & np.isfinite(y))
                # Outside the projection's or a shift grid's area: treated as not covered.
                x = np.where(bad, np.nan, x)
                y = np.where(bad, np.nan, y)
        for p in self.pieces:
            todo = ~ok
            if not todo.any():
                break
            v, k = p.sample(x[todo], y[todo])
            idx = np.flatnonzero(todo)[k]
            out[idx] = v[k]
            ok[idx] = True
        for iu, il in self.seams:
            todo = ~ok
            if not todo.any():
                break
            v, k = _seam_sample(self.pieces[iu], self.pieces[il], x[todo], y[todo])
            idx = np.flatnonzero(todo)[k]
            out[idx] = v[k]
            ok[idx] = True
        if self.to_egm is not None and ok.any():
            h = np.asarray(self.to_egm.transform(x[ok], y[ok], out[ok])[2], dtype=np.float64)
            if not np.all(np.isfinite(h)):
                i = np.flatnonzero(ok)[~np.isfinite(h)][0]
                raise ElevationDataError(
                    f"elevation source {spec.name!r}: converting {spec.vertical_datum} to EGM2008 failed at "
                    f"lat {lat[i]:.6f}, lon {lon[i]:.6f} (outside the datum grid?)"
                )
            out[ok] = h
        return out, ok


@dataclass
class _Source:
    """One elevation source as opened for a site: one or more parts, looked up in order."""

    spec: ElevationSource
    parts: list[_Part]
    resolution_m: float

    @property
    def name(self) -> str:
        return self.spec.name

    def sample(self, lat: FloatArray, lon: FloatArray) -> tuple[FloatArray, np.ndarray]:
        """EGM2008 heights and a covered mask, for 1-D arrays of points."""
        out = np.full(lat.shape, np.nan)
        ok = np.zeros(lat.shape, bool)
        for part in self.parts:
            todo = ~ok
            if not todo.any():
                break
            v, k = part.sample(lat[todo], lon[todo], self.spec)
            idx = np.flatnonzero(todo)[k]
            out[idx] = v[k]
            ok[idx] = True
        return out, ok


def _read_float(ds: rasterio.io.DatasetReader, window: rasterio.windows.Window) -> np.ndarray:
    """Band 1 inside window as float64 if the file holds float64, else float32, with NaN where
    GDAL's mask says there is no data (a nodata value, an internal mask or an alpha band).

    Reads straight into the float type and blanks no-data posts in place, comparing with the
    nodata value when that is all the mask is. A masked-array read, or GDAL's mask read, each
    hold about one more copy of the block, which for a 5 km lidar tile is 100 MB or more.
    """
    dtype = np.float64 if ds.dtypes[0] == "float64" else np.float32
    values = ds.read(1, window=window, out_dtype=dtype)
    flags = ds.mask_flag_enums[0]
    if MaskFlags.all_valid in flags:
        pass
    elif flags == [MaskFlags.nodata]:
        nodata = dtype(ds.nodata)  # the comparison GDAL makes, in the type read
        if not np.isnan(nodata):
            values[values == nodata] = np.nan
    else:  # an internal mask or an alpha band
        values[ds.read_masks(1, window=window) == 0] = np.nan
    return values


def _geographic_resolution_m(grid: _Grid, lat_c: float, lon_c: float) -> float:
    d_lat = float(_GEOD.inv(lon_c, lat_c, lon_c, lat_c + abs(grid.dy))[2])
    d_lon = float(_GEOD.inv(lon_c, lat_c, lon_c + abs(grid.dx), lat_c)[2])
    return max(d_lat, d_lon)


def _open_glo30(spec: ElevationSource, site: SiteSpec, paths: list[Path]) -> _Source:
    """Mosaic the tiles of each longitude-spacing band onto that band's lattice of posts."""
    south, north, west, east = _read_bounds(site)
    bands: dict[tuple[float, float], list[tuple[Path, rasterio.Affine, int, int]]] = {}
    for p in paths:
        with rasterio.open(p) as ds:
            if ds.crs is None or CRS.from_user_input(ds.crs).to_epsg() != 4326:
                raise ElevationDataError(f"GLO-30 tile {p} is not in WGS84 degrees (CRS {ds.crs})")
            t = ds.transform
            key = (round(t.a * 3600 * 1000) / 1000, round(-t.e * 3600 * 1000) / 1000)  # spacing, arc seconds
            bands.setdefault(key, []).append((p, t, ds.width, ds.height))
    pieces = []
    for (_sx, _sy), tiles in bands.items():
        dx = tiles[0][1].a
        dy = -tiles[0][1].e
        # Lattice indices: post longitude = j * dx, post latitude = i * dy.
        tile_ranges = []
        for p, t, w, h in tiles:
            x0, y0 = t.c + 0.5 * t.a, t.f + 0.5 * t.e  # center of the first post
            j0, i0 = round(x0 / dx), round(y0 / dy)
            tile_ranges.append((p, j0, i0, w, h))
        i_lo = max(math.floor(south / dy), min(i0 - h + 1 for _, _, i0, _, h in tile_ranges))
        i_hi = min(math.ceil(north / dy), max(i0 for _, _, i0, _, _ in tile_ranges))
        j_lo = max(math.floor(west / dx), min(j0 for _, j0, _, _, _ in tile_ranges))
        j_hi = min(math.ceil(east / dx), max(j0 + w - 1 for _, j0, _, w, _ in tile_ranges))
        if i_hi < i_lo or j_hi < j_lo:
            continue
        mosaic = np.full((i_hi - i_lo + 1, j_hi - j_lo + 1), np.nan, dtype=np.float32)
        for p, j0, i0, w, h in tile_ranges:
            # Overlap of this tile with the wanted lattice block, in lattice indices.
            a_hi, a_lo = min(i_hi, i0), max(i_lo, i0 - h + 1)
            b_lo, b_hi = max(j_lo, j0), min(j_hi, j0 + w - 1)
            if a_hi < a_lo or b_hi < b_lo:
                continue
            window = rasterio.windows.Window(b_lo - j0, i0 - a_hi, b_hi - b_lo + 1, a_hi - a_lo + 1)
            with rasterio.open(p) as ds:
                block = _read_float(ds, window)
            mosaic[i_hi - a_hi : i_hi - a_lo + 1, b_lo - j_lo : b_hi - j_lo + 1] = block
        pieces.append(_Grid(mosaic, j_lo * dx, i_hi * dy, dx, -dy))
    # North to south, so seams pair each band with the one below it.
    pieces.sort(key=lambda g: -g.y0)
    seams = [(k, k + 1) for k in range(len(pieces) - 1)]
    lat_c = 0.5 * (site.bounds.south_deg + site.bounds.north_deg)
    lon_c = 0.5 * (site.bounds.west_deg + site.bounds.east_deg)
    res = max((_geographic_resolution_m(g, lat_c, lon_c) for g in pieces), default=float("nan"))
    if not pieces:
        log.warning("elevation source %r: no GLO-30 data inside the site's bounds", spec.name)
    to_egm = _height_transformer(CRS.from_epsg(4326), spec)
    return _Source(spec, [_Part(pieces, None, to_egm, seams)], res)


def _file_crs(path: Path, spec: ElevationSource) -> CRS:
    with rasterio.open(path) as ds:
        if ds.crs is None:
            raise ElevationDataError(f"elevation source {spec.name!r}: {path} has no coordinate reference system")
        crs = CRS.from_user_input(ds.crs)
    horizontal, vertical = _split_crs(crs)
    if vertical is not None:
        want = VERTICAL_CRS_EPSG[spec.vertical_datum]
        if vertical.to_epsg() != want:
            raise ElevationDataError(
                f"elevation source {spec.name!r}: {path} says its heights are {vertical.name}, "
                f"but the site file says {spec.vertical_datum} (EPSG:{want})"
            )
    return horizontal


@dataclass
class _TileInfo:
    """Header of one file of a "file" source."""

    path: Path
    horizontal: CRS
    transform: rasterio.Affine
    width: int
    height: int
    float64: bool  # read as float64 (the file holds float64); otherwise float32

    # GDAL reports the geotransform of pixel corners even for PixelIsPoint files (it shifts by
    # half a pixel itself), so post centers are always at (col + 0.5, row + 0.5).
    @property
    def x0(self) -> float:
        return self.transform.c + 0.5 * self.transform.a  # first post center

    @property
    def y0(self) -> float:
        return self.transform.f + 0.5 * self.transform.e


@dataclass
class _TileGroup:
    """Files on one grid: the same horizontal CRS and spacing, posts differing by whole posts."""

    tiles: list[_TileInfo]

    @property
    def first(self) -> _TileInfo:
        return self.tiles[0]

    def offset(self, t: _TileInfo) -> tuple[int, int] | None:
        """(row, column) of t's first post on this group's lattice, or None if t is not on it."""
        f = self.first
        if not t.horizontal.equals(f.horizontal):
            return None
        tol = 1e-9  # relative tolerance on the spacing
        if abs(t.transform.a - f.transform.a) > tol * abs(f.transform.a):
            return None
        if abs(t.transform.e - f.transform.e) > tol * abs(f.transform.e):
            return None
        fc = (t.x0 - f.x0) / f.transform.a
        fr = (t.y0 - f.y0) / f.transform.e
        if abs(fc - round(fc)) > 1e-6 or abs(fr - round(fr)) > 1e-6:  # in posts
            return None
        return round(fr), round(fc)


def _tile_info(path: Path, spec: ElevationSource) -> _TileInfo:
    horizontal = _file_crs(path, spec)
    with rasterio.open(path) as ds:
        t = ds.transform
        if t.b != 0 or t.d != 0:
            raise ElevationDataError(f"elevation source {spec.name!r}: {path} is rotated or sheared, which is not supported")
        return _TileInfo(path, horizontal, t, ds.width, ds.height, ds.dtypes[0] == "float64")


def _group_tiles(tiles: list[_TileInfo]) -> list[_TileGroup]:
    """Put each file in the first group whose grid it shares, else in a new group."""
    groups: list[_TileGroup] = []
    for t in tiles:
        for g in groups:
            if g.offset(t) is not None:
                g.tiles.append(t)
                break
        else:
            groups.append(_TileGroup([t]))
    return groups


def _window_with_margin(
    ds: rasterio.io.DatasetReader, bounds: tuple[float, float, float, float]
) -> rasterio.windows.Window | None:
    """The part of ds inside bounds (left, bottom, right, top, in its CRS), plus one post on every
    side so points at the edge of the area have neighbors. None if fewer than one post overlaps."""
    full = rasterio.windows.Window(0, 0, ds.width, ds.height)
    try:
        win = rasterio.windows.from_bounds(*bounds, transform=ds.transform)
        col0 = math.floor(win.col_off) - 1
        row0 = math.floor(win.row_off) - 1
        col1 = math.ceil(win.col_off + win.width) + 1
        row1 = math.ceil(win.row_off + win.height) + 1
        win = rasterio.windows.Window(col0, row0, col1 - col0, row1 - row0).intersection(full)
    except rasterio.errors.WindowError:
        return None
    if win.width < 1 or win.height < 1:
        return None
    return win


def _mosaic(group: _TileGroup, bounds: tuple[float, float, float, float], spec: ElevationSource) -> _Grid | None:
    """One grid holding every post of the group's files inside bounds (in the group's CRS).

    Posts no file supplies, such as a missing tile, are NaN (no data). Where files overlap, the
    earlier file's posts are kept unless they are NaN.
    """
    f = group.first
    windows = []  # (tile, window, lattice row and column of the window's first post)
    for t in group.tiles:
        with rasterio.open(t.path) as ds:
            win = _window_with_margin(ds, bounds)
        if win is None:
            log.debug("elevation source %r: %s is outside the site's bounds; skipped", spec.name, t.path)
            continue
        r0, c0 = group.offset(t)  # type: ignore[misc]
        windows.append((t, win, r0 + int(win.row_off), c0 + int(win.col_off)))
    if not windows:
        return None
    i_lo = min(i for _, _, i, _ in windows)
    j_lo = min(j for _, _, _, j in windows)
    i_hi = max(i + int(w.height) for _, w, i, _ in windows)
    j_hi = max(j + int(w.width) for _, w, _, j in windows)
    if i_hi - i_lo < 2 or j_hi - j_lo < 2:
        return None
    dtype = np.float64 if any(t.float64 for t, _, _, _ in windows) else np.float32
    mosaic = np.full((i_hi - i_lo, j_hi - j_lo), np.nan, dtype=dtype)
    for t, win, i, j in windows:
        with rasterio.open(t.path) as ds:
            block = _read_float(ds, win)
        dest = mosaic[i - i_lo : i - i_lo + block.shape[0], j - j_lo : j - j_lo + block.shape[1]]
        np.copyto(dest, block, where=np.isnan(dest))
    a, e = f.transform.a, f.transform.e
    return _Grid(mosaic, f.x0 + j_lo * a, f.y0 + i_lo * e, a, e)


def _open_file(spec: ElevationSource, site: SiteSpec, paths: list[Path]) -> _Source:
    """Read the source's files for the site's bounds plus _MARGIN_M (module docstring, "Local files")."""
    south, north, west, east = _read_bounds(site)
    tiles = [_tile_info(p, spec) for p in paths]
    groups = _group_tiles(tiles)
    parts: list[_Part] = []
    transformers: list[tuple[CRS, Transformer | None, Transformer | None]] = []
    resolutions = []
    for g in groups:
        horizontal = g.first.horizontal
        for crs, to_xy, to_egm in transformers:
            if crs.equals(horizontal):
                break
        else:
            to_xy, to_egm = _horizontal_transformer(horizontal, spec), _height_transformer(horizontal, spec)
            transformers.append((horizontal, to_xy, to_egm))
        bounds = rasterio.warp.transform_bounds("EPSG:4326", horizontal, west, south, east, north, densify_pts=21)
        grid = _mosaic(g, bounds, spec)
        if grid is None:
            continue
        parts.append(_Part([grid], to_xy, to_egm))
        if horizontal.is_geographic:
            lat_c = 0.5 * (site.bounds.south_deg + site.bounds.north_deg)
            lon_c = 0.5 * (site.bounds.west_deg + site.bounds.east_deg)
            resolutions.append(_geographic_resolution_m(grid, lat_c, lon_c))
        else:
            unit_m = horizontal.axis_info[0].unit_conversion_factor
            resolutions.append(max(abs(grid.dx), abs(grid.dy)) * unit_m)
    log.info(
        "elevation source %r: %d file(s) on %d grid(s), %d grid(s) inside the site's bounds",
        spec.name, len(tiles), len(groups), len(parts),
    )
    if not parts:
        log.warning("elevation source %r: none of its files covers the site's bounds (%s)", spec.name, spec.path)
    return _Source(spec, parts, max(resolutions, default=float("nan")))


# --- public API ----------------------------------------------------------------------------------


def _ensure(site: SiteSpec, specs: list[ElevationSource]) -> dict[str, list[Path]]:
    """ensure_dem, with the files of each source kept apart."""
    found: dict[str, list[Path]] = {}
    for spec in specs:
        if spec.type == "copernicus_glo30":
            found[spec.name] = _ensure_glo30(site)
            _height_transformer(CRS.from_epsg(4326), spec)
        elif spec.type == "file":
            paths = _file_paths(spec, site)
            checked: list[CRS] = []
            for path in paths:
                horizontal = _file_crs(path, spec)
                if not any(horizontal.equals(c) for c in checked):
                    _horizontal_transformer(horizontal, spec)
                    _height_transformer(horizontal, spec)
                    checked.append(horizontal)
            found[spec.name] = paths
        else:
            raise ValueError(f"elevation source {spec.name!r}: unknown type {spec.type!r}")
    return found


def ensure_dem(site: SiteSpec, source_names: Sequence[str]) -> list[Path]:
    """Make sure the chosen sources' data covering the site's bounds is on disk. Returns the paths.

    Downloads only what is missing, for sources that are downloadable. Raises with a clear message
    if a download fails or a local file is missing (FileNotFoundError, also when a glob pattern
    matches no file).

    GLO-30 tiles go to <data folder>/glo30/ (<site folder>/dem/ for a site without a data folder).
    The PROJ grids needed to convert a source's heights to EGM2008 are fetched too, into PROJ's
    user data folder.
    """
    found = _ensure(site, _check_names(site, source_names))
    return [p for paths in found.values() for p in paths]


class Dem:
    """Ground elevation for one site from a chosen, ordered list of its elevation sources.

    Each source is read for the site's bounds plus about 1 km; points outside that are not
    covered by it.
    """

    def __init__(self, sources: list[_Source]):
        """Use Dem.from_site. Takes opened sources in priority order."""
        if not sources:
            raise ValueError("sources: a Dem needs at least one elevation source")
        self._sources = sources

    @classmethod
    def from_site(cls, site: SiteSpec, source_names: Sequence[str]) -> "Dem":
        """Open the named sources, in priority order, downloading first if needed.

        Callers normally pass scenario.elevation_order(scenario).
        """
        specs = _check_names(site, source_names)
        found = _ensure(site, specs)
        sources = []
        for spec in specs:
            if spec.type == "copernicus_glo30":
                sources.append(_open_glo30(spec, site, found[spec.name]))
            else:
                sources.append(_open_file(spec, site, found[spec.name]))
        return cls(sources)

    @property
    def source_names(self) -> list[str]:
        """The sources in use, in priority order."""
        return [s.name for s in self._sources]

    def _lookup(self, lat_deg: ArrayLike, lon_deg: ArrayLike) -> tuple[FloatArray, np.ndarray, tuple[int, ...]]:
        """(heights, index of the source used or -1, broadcast shape), flattened."""
        lat = np.asarray(lat_deg, dtype=np.float64)
        lon = np.asarray(lon_deg, dtype=np.float64)
        lat, lon = np.broadcast_arrays(lat, lon)
        shape = lat.shape
        lat, lon = lat.ravel(), lon.ravel()
        if not np.all(np.isfinite(lat)):
            raise ValueError("lat_deg must be finite")
        if not np.all(np.isfinite(lon)):
            raise ValueError("lon_deg must be finite")
        if np.any(np.abs(lat) > 90):
            raise ValueError("lat_deg must be between -90 and 90 degrees")
        lon = (lon + 180.0) % 360.0 - 180.0
        h = np.full(lat.shape, np.nan)
        which = np.full(lat.shape, -1, dtype=np.intp)
        for k, src in enumerate(self._sources):
            todo = which < 0
            if not todo.any():
                break
            v, ok = src.sample(lat[todo], lon[todo])
            idx = np.flatnonzero(todo)[ok]
            h[idx] = v[ok]
            which[idx] = k
        return h, which, shape

    def _raise_uncovered(self, lat: FloatArray, lon: FloatArray, which: np.ndarray) -> None:
        bad = np.flatnonzero(which < 0)
        if bad.size:
            i = bad[0]
            raise OutsideTerrainError(
                f"lat_deg, lon_deg: {bad.size} point(s) are not covered by elevation source(s) {self.source_names} "
                f"(first: lat {lat[i]:.6f}, lon {lon[i]:.6f}). Each source covers only the site's bounds plus about "
                f"{_MARGIN_M:.0f} m, and only where it has data."
            )

    def elevation_amsl_m(self, lat_deg: ArrayLike, lon_deg: ArrayLike) -> FloatArray:
        """Ground height above mean sea level (EGM2008), meters, bilinear between grid posts,
        from the first source covering each point.

        Raises OutsideTerrainError (a ValueError) for any point no chosen source covers.
        """
        h, which, shape = self._lookup(lat_deg, lon_deg)
        lat, lon = (np.broadcast_to(np.asarray(a, dtype=np.float64), shape).ravel() for a in (lat_deg, lon_deg))
        self._raise_uncovered(lat, lon, which)
        return np.asarray(h.reshape(shape), dtype=np.float64)

    def source_name(self, lat_deg: ArrayLike, lon_deg: ArrayLike) -> list[str]:
        """Which source each point's height comes from (its ElevationSource.name).

        One name per point, in the order of the flattened, broadcast inputs. Raises
        OutsideTerrainError (a ValueError) for any point no chosen source covers.
        """
        _, which, shape = self._lookup(lat_deg, lon_deg)
        lat, lon = (np.broadcast_to(np.asarray(a, dtype=np.float64), shape).ravel() for a in (lat_deg, lon_deg))
        self._raise_uncovered(lat, lon, which)
        return [self._sources[k].name for k in which]

    @property
    def resolution_m(self) -> float:
        """Approximate grid spacing of the coarsest chosen source, meters.

        For a source in degrees, the larger of its north-south and east-west post spacings at the
        site's center. Sources with no data inside the site are left out.
        """
        values = [s.resolution_m for s in self._sources if np.isfinite(s.resolution_m)]
        if not values:
            raise ValueError("none of the chosen elevation sources has data inside the site")
        return float(max(values))


def terrain_profile(
    dem: Dem,
    tag_lat_deg: float,
    tag_lon_deg: float,
    drone_lat_deg: float,
    drone_lon_deg: float,
    clutter: ClutterSpec | None = None,
    spacing_m: float | None = None,
) -> TerrainProfile:
    """Ground along the geodesic from the tag (index 0) to the point under the drone (last index).

    spacing_m defaults to the elevation data's resolution. The two end points are always
    included. If clutter is given, every point gets that class and height. Each point's
    elevation_source records which source its height came from.

    The points are evenly spaced: the path is cut into ceil(length / spacing_m) equal steps, so
    the actual step is the largest one not longer than spacing_m. Terrain models that take a
    profile (ITM in particular) expect even spacing. Raises ValueError if the tag and the point
    under the drone coincide, since a profile needs two distinct points, and OutsideTerrainError
    (a ValueError) if any point of the profile is not covered by a chosen elevation source.
    """
    for name, v in (
        ("tag_lat_deg", tag_lat_deg),
        ("tag_lon_deg", tag_lon_deg),
        ("drone_lat_deg", drone_lat_deg),
        ("drone_lon_deg", drone_lon_deg),
    ):
        if not np.isfinite(v):
            raise ValueError(f"{name} must be finite")
    for name, v in (("tag_lat_deg", tag_lat_deg), ("drone_lat_deg", drone_lat_deg)):
        if abs(v) > 90:
            raise ValueError(f"{name} must be between -90 and 90 degrees")
    if spacing_m is None:
        spacing_m = dem.resolution_m
    if not (np.isfinite(spacing_m) and spacing_m > 0):
        raise ValueError(f"spacing_m must be positive, got {spacing_m}")

    # Karney's geodesic (pyproj Geod): initial azimuth and length of the tag-to-drone geodesic,
    # then points along it by the direct problem.
    az, _, length_m = _GEOD.inv(tag_lon_deg, tag_lat_deg, drone_lon_deg, drone_lat_deg)
    if length_m <= 0:
        raise ValueError(
            "tag_lat_deg, tag_lon_deg, drone_lat_deg, drone_lon_deg: the tag and the point under the drone "
            "coincide, so there is no path to profile"
        )
    n_steps = max(1, math.ceil(length_m / spacing_m - 1e-9))
    distance = length_m * np.arange(n_steps + 1, dtype=np.float64) / n_steps
    lon, lat, _ = _GEOD.fwd(
        np.full(n_steps + 1, float(tag_lon_deg)), np.full(n_steps + 1, float(tag_lat_deg)), np.full(n_steps + 1, az), distance
    )
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    # The direct problem lands on the far end to nanometers; set both ends exactly.
    lat[0], lon[0] = tag_lat_deg, tag_lon_deg
    lat[-1], lon[-1] = drone_lat_deg, drone_lon_deg
    distance[-1] = length_m

    h, which, _ = dem._lookup(lat, lon)
    dem._raise_uncovered(lat, lon, which)
    names = dem.source_names
    return TerrainProfile(
        distance_m=distance,
        ground_amsl_m=h,
        lat_deg=lat,
        lon_deg=lon,
        clutter_class=None if clutter is None else [clutter.clutter_class] * len(distance),
        clutter_height_m=None if clutter is None else np.full(len(distance), float(clutter.height_m)),
        elevation_source=[names[k] for k in which],
    )
