"""Background pictures of a site for the viewer: imagery tiles, imagery files and a hillshade.

Nothing computed depends on these; they only help a person see where a point is. Task rp1-3,
built to docs/INTERFACES.md section 7 ("Imagery is optional and per site").

Imagery sources (scenario.ImagerySource) come in two types:

- "xyz_tiles": a tile server numbering 256-pixel tiles in Web Mercator (EPSG:3857) by zoom z, column
  x and row y, as OpenStreetMap does ("Slippy map tilenames", OpenStreetMap wiki,
  https://wiki.openstreetmap.org/wiki/Slippy_map_tilenames). download_tiles fetches the tiles
  covering the site's bounds at the zoom whose ground resolution is nearest 1 m per pixel (capped by
  the source's max_zoom) into <site data folder>/imagery/<source name>/<z>/<x>/<y>.<ext>.
- "file": a georeferenced GeoTIFF (or glob of them) in the site's data folder, read as it is.

**API keys.** A key is read from the environment variable the source names, at download time,
and only put into the address of the request. It is never written to a file, a cache path, a log
line, an exception message or a page: cache paths are built from the source's name and the tile
numbers, logged addresses show "***" in its place, and errors from the request are reworded with
the key removed. tests/test_imagery.py checks each of these.

resample() puts a source onto a square in the site's local east-north-up frame (the frame of the
signal volumes, maps/volume.py), and hillshade() draws shaded relief from the site's elevation
data on the same kind of square. Both return a Picture: an RGB image with the attribution to show
beside it.
"""

from __future__ import annotations

import glob
import logging
import math
import os
import urllib.error
import urllib.parse
import urllib.request
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rasterio
import rasterio.warp
from rasterio.enums import Resampling
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import Affine, from_origin

from . import geometry
from .scenario import ImagerySource, SiteSpec
from .terrain import _read_bounds
from .types import GeoPoint

log = logging.getLogger(__name__)

# Web Mercator (EPSG:3857) on the WGS84 semi-major axis; 256-pixel tiles. The ground resolution of
# zoom z at latitude phi is cos(phi) * 2 pi R / (256 * 2^z) meters per pixel (J. Schwartz, "Bing
# Maps Tile System", Microsoft, https://learn.microsoft.com/bingmaps/articles/bing-maps-tile-system,
# "Ground Resolution and Map Scale").
EARTH_RADIUS_M = 6378137.0
TILE_PX = 256
HALF_WORLD_M = math.pi * EARTH_RADIUS_M
TARGET_RESOLUTION_M = 1.0  # prefetch takes the zoom nearest this many meters per pixel

# The hillshade's light: from the north-west (azimuth 315 degrees) at 45 degrees above the horizon,
# the cartographic convention and the default of GDAL's gdaldem hillshade
# (https://gdal.org/programs/gdaldem.html).
SUN_AZIMUTH_DEG = 315.0
SUN_ELEVATION_DEG = 45.0
DEFAULT_HILLSHADE_RESOLUTION_M = 2.0

_USER_AGENT = "rf_prop imagery module (https://github.com/dynamic-and-active-systems-lab/rf_prop)"
_TIMEOUT_S = 60.0
_EMPTY = ".empty"  # marker beside a tile the server does not have (HTTP 404), so it is not asked for again
_REDACTED = "***"


class ImageryError(RuntimeError):
    """Imagery could not be fetched or read. The message never contains an API key."""


@dataclass
class Picture:
    """A background picture on a square of the site's local frame.

    rgb: (n_north, n_east, 3) uint8, rows from south to north, columns from west to east, the
    same order as a signal volume's arrays. valid: (n_north, n_east) bool, False where the source
    has no data. east_m, north_m: pixel centers, meters from the site's reference point.
    """

    name: str
    label: str
    rgb: np.ndarray
    valid: np.ndarray
    east_m: np.ndarray
    north_m: np.ndarray
    resolution_m: float
    attribution: str = ""
    license: str = ""
    notes: list[str] = field(default_factory=list)


# --- sources ------------------------------------------------------------------------------------


def source_by_name(site: SiteSpec, name: str) -> ImagerySource:
    for s in site.imagery_sources:
        if s.name == name:
            return s
    raise ValueError(f"site {site.name!r} has no imagery source {name!r}; it lists "
                     f"{[s.name for s in site.imagery_sources] or 'none'}")


def zoom_for(lat_deg: float, max_zoom: int, resolution_m: float = TARGET_RESOLUTION_M) -> int:
    """The Web Mercator zoom whose ground resolution at lat_deg is nearest resolution_m per pixel
    (nearest in the ratio, so in log2), at most max_zoom."""
    res0 = math.cos(math.radians(lat_deg)) * 2.0 * HALF_WORLD_M / TILE_PX  # zoom 0
    return int(max(0, min(max_zoom, round(math.log2(res0 / resolution_m)))))


def site_zoom(site: SiteSpec, source: ImagerySource) -> int:
    """The zoom a site's tiles are fetched and read at: nearest 1 m per pixel at the reference point."""
    return zoom_for(site.reference.lat_deg, int(source.max_zoom))


def mercator_px(lat_deg, lon_deg, z: int) -> tuple[np.ndarray, np.ndarray]:
    """Global pixel position (column, row from the top) of points at zoom z ("Slippy map tilenames")."""
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    n = TILE_PX * 2.0**z
    x = (np.asarray(lon_deg, dtype=np.float64) + 180.0) / 360.0 * n
    y = (1.0 - np.arcsinh(np.tan(lat)) / math.pi) / 2.0 * n
    return x, y


def tiles_for_bounds(south_deg: float, north_deg: float, west_deg: float, east_deg: float, z: int) -> list[tuple[int, int]]:
    """(x, y) of every tile at zoom z touching the latitude-longitude box."""
    x0, y0 = mercator_px(north_deg, west_deg, z)
    x1, y1 = mercator_px(south_deg, east_deg, z)
    last = 2**z - 1
    xs = range(max(0, int(x0 // TILE_PX)), min(last, int(x1 // TILE_PX)) + 1)
    ys = range(max(0, int(y0 // TILE_PX)), min(last, int(y1 // TILE_PX)) + 1)
    return [(x, y) for x in xs for y in ys]


def cache_folder(site: SiteSpec, source: ImagerySource) -> Path:
    """Where a tile source's tiles live: <site data folder>/imagery/<source name>/."""
    from .scenario import data_dir

    base = site.data_folder if site.data_folder is not None else data_dir() / site.name
    return base / "imagery" / source.name


def _extension(url: str) -> str:
    """The tile files' extension, from the address's path (never its query, where keys go)."""
    path = urllib.parse.urlsplit(url).path
    ext = Path(path).suffix.lower()
    return ext if ext and len(ext) <= 6 and ext[1:].isalnum() else ".tile"


def tile_path(site: SiteSpec, source: ImagerySource, z: int, x: int, y: int) -> Path:
    return cache_folder(site, source) / str(z) / str(x) / f"{y}{_extension(source.url or '')}"


def _api_key(source: ImagerySource) -> str | None:
    if source.api_key_env is None:
        return None
    key = os.environ.get(source.api_key_env, "")
    if not key:
        raise ImageryError(f"imagery source {source.name!r} needs an API key in the environment variable "
                           f"{source.api_key_env}, which is not set")
    return key


def _redact(text: str, key: str | None) -> str:
    if not key:
        return text
    for form in {key, urllib.parse.quote(key, safe=""), urllib.parse.quote_plus(key)}:
        text = text.replace(form, _REDACTED)
    return text


def _tile_url(source: ImagerySource, z: int, x: int, y: int, key: str | None) -> str:
    url = source.url.replace("{z}", str(z)).replace("{x}", str(x)).replace("{y}", str(y))
    if "{api_key}" in url:
        url = url.replace("{api_key}", urllib.parse.quote(key or "", safe=""))
    return url


def _fetch(url: str, dest: Path, key: str | None) -> bool:
    """Download url to dest through a temporary file. False if the server has no such tile (404)."""
    shown = _redact(url, key)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    log.info("downloading %s", shown)
    problem = None
    try:
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as r, open(part, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            part.unlink(missing_ok=True)
            return False
        problem = f"HTTP {e.code} {_redact(str(e.reason), key)}"
    except (urllib.error.URLError, OSError) as e:
        problem = _redact(str(e), key)
    if problem is not None:
        # Raised outside the except clause, so the original error, whose address holds the key, is
        # neither the cause nor the context of this one and is not printed with it.
        part.unlink(missing_ok=True)
        raise ImageryError(f"could not download {shown}: {problem}")
    part.replace(dest)
    return True


@dataclass
class TileDownload:
    source: str
    zoom: int
    tiles: int = 0
    fetched: int = 0
    missing: int = 0
    size_bytes: int = 0
    folder: Path | None = None

    def line(self) -> str:
        return (f"  {self.source}: {self.tiles} tile(s) at zoom {self.zoom} in {self.folder} "
                f"({self.size_bytes / 1e6:.1f} MB), {self.fetched} downloaded now, {self.missing} not offered by the server")


def download_tiles(site: SiteSpec, source: ImagerySource) -> TileDownload:
    """Fetch every tile of an xyz_tiles source covering the site's bounds plus the margin elevation is
    read with (about 1 km, terrain._MARGIN_M) that is not on disk yet, so a transmitter's square near
    the edge of the bounds still has imagery."""
    if source.type != "xyz_tiles":
        raise ValueError(f"imagery source {source.name!r} is of type {source.type!r}, not xyz_tiles")
    z = site_zoom(site, source)
    tiles = tiles_for_bounds(*_read_bounds(site), z)  # (south, north, west, east) with the margin
    result = TileDownload(source.name, z, tiles=len(tiles), folder=cache_folder(site, source) / str(z))
    key = None
    for x, y in tiles:
        dest = tile_path(site, source, z, x, y)
        empty = dest.with_name(dest.name + _EMPTY)
        if not dest.is_file() and not empty.is_file():
            if key is None:
                key = _api_key(source) or ""
            if _fetch(_tile_url(source, z, x, y, key), dest, key):
                result.fetched += 1
            else:
                empty.parent.mkdir(parents=True, exist_ok=True)
                empty.touch()
        if dest.is_file():
            result.size_bytes += dest.stat().st_size
        else:
            result.missing += 1
    log.info("imagery %s: %d tiles at zoom %d, %d fetched, %d missing", source.name, len(tiles), z, result.fetched, result.missing)
    return result


def file_paths(source: ImagerySource) -> list[Path]:
    """The files of a "file" source, in order of path (a glob may match several)."""
    pattern = str(source.path)
    return sorted(Path(p) for p in glob.glob(pattern)) if any(c in pattern for c in "*?[") else (
        [Path(pattern)] if Path(pattern).is_file() else [])


def has_data(site: SiteSpec, source: ImagerySource) -> bool:
    """True if anything of the source is on disk: a file, or at least one tile at the site's zoom."""
    if source.type == "file":
        return bool(file_paths(source))
    folder = cache_folder(site, source) / str(site_zoom(site, source))
    ext = _extension(source.url or "")
    return folder.is_dir() and any(folder.glob(f"*/*{ext}"))


# --- reading and resampling -----------------------------------------------------------------------


def _read_rgba(path: Path) -> np.ndarray:
    """(4, h, w) uint8 RGBA from an image file of any band layout GDAL reads (PNG, JPEG, WebP)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        try:
            with rasterio.open(path) as ds:
                a = ds.read()
                cmap = ds.colormap(1) if ds.count == 1 and ds.colorinterp[0].name == "palette" else None
                mask = ds.dataset_mask()
        except rasterio.errors.RasterioIOError as e:
            raise ImageryError(f"could not read the image {path}: {e}") from None
    if cmap is not None:
        lut = np.array([cmap.get(i, (0, 0, 0, 0)) for i in range(256)], dtype=np.uint8)
        return np.moveaxis(lut[a[0]], -1, 0)
    a = a.astype(np.uint8, copy=False) if a.dtype == np.uint8 else np.clip(a, 0, 255).astype(np.uint8)
    if a.shape[0] in (1, 2):
        rgb = np.repeat(a[:1], 3, axis=0)
        alpha = a[1:2] if a.shape[0] == 2 else mask[None]
    else:
        rgb = a[:3]
        alpha = a[3:4] if a.shape[0] >= 4 else mask[None]
    return np.concatenate([rgb, alpha.astype(np.uint8)], axis=0)


def _square(origin: GeoPoint, center_east_m: float, center_north_m: float, extent_m: float, resolution_m: float):
    """Pixel centers (east, north axes) and the north-up transform of a square in the local frame."""
    if not (math.isfinite(resolution_m) and resolution_m > 0):
        raise ValueError(f"resolution_m must be positive, got {resolution_m}")
    if not (math.isfinite(extent_m) and extent_m >= resolution_m):
        raise ValueError(f"extent_m must be at least resolution_m, got {extent_m}")
    n = int(math.ceil(extent_m / resolution_m - 1e-9))
    west = center_east_m - n * resolution_m / 2.0
    south = center_north_m - n * resolution_m / 2.0
    east_axis = west + (np.arange(n) + 0.5) * resolution_m
    north_axis = south + (np.arange(n) + 0.5) * resolution_m
    transform = from_origin(west, south + n * resolution_m, resolution_m, resolution_m)
    return east_axis, north_axis, transform, n


def _local_crs(origin: GeoPoint) -> str:
    from .maps.volume import orthographic_proj4  # the projection whose x, y are the local frame's east, north

    return orthographic_proj4(origin.lat_deg, origin.lon_deg)


def _warp_into(src: np.ndarray, src_transform: Affine, src_crs, dst: np.ndarray, dst_transform: Affine, dst_crs) -> None:
    rasterio.warp.reproject(source=src, destination=dst, src_transform=src_transform, src_crs=src_crs,
                            dst_transform=dst_transform, dst_crs=dst_crs, resampling=Resampling.bilinear)


def _tile_mosaic(site: SiteSpec, source: ImagerySource, lat: np.ndarray, lon: np.ndarray):
    """RGBA mosaic (4, h, w) of the cached tiles covering the given points, its EPSG:3857
    transform, and how many tiles were wanted and found."""
    z = site_zoom(site, source)
    tiles = tiles_for_bounds(float(lat.min()), float(lat.max()), float(lon.min()), float(lon.max()), z)
    xs = sorted({t[0] for t in tiles})
    ys = sorted({t[1] for t in tiles})
    mosaic = np.zeros((4, len(ys) * TILE_PX, len(xs) * TILE_PX), dtype=np.uint8)
    found = 0
    for x, y in tiles:
        p = tile_path(site, source, z, x, y)
        if not p.is_file():
            continue
        a = _read_rgba(p)
        if a.shape[1:] != (TILE_PX, TILE_PX):
            raise ImageryError(f"tile {p} is {a.shape[2]} by {a.shape[1]} pixels, expected {TILE_PX} by {TILE_PX}")
        r, c = (y - ys[0]) * TILE_PX, (x - xs[0]) * TILE_PX
        mosaic[:, r:r + TILE_PX, c:c + TILE_PX] = a
        found += 1
    px_m = 2.0 * HALF_WORLD_M / (TILE_PX * 2**z)
    transform = from_origin(-HALF_WORLD_M + xs[0] * TILE_PX * px_m, HALF_WORLD_M - ys[0] * TILE_PX * px_m, px_m, px_m)
    return mosaic, transform, len(tiles), found, z


def resample(site: SiteSpec, source: ImagerySource | str, center_east_m: float, center_north_m: float,
             extent_m: float, resolution_m: float) -> Picture:
    """A source on a square extent_m on a side centered at (center_east_m, center_north_m) of the site's
    local frame, at resolution_m per pixel, by bilinear resampling (rasterio.warp.reproject).

    Reads only what is on disk; a tile or file that is missing leaves its part of the square invalid.
    """
    src = source_by_name(site, source) if isinstance(source, str) else source
    origin = GeoPoint(site.reference.lat_deg, site.reference.lon_deg, 0.0)
    east_axis, north_axis, dst_transform, n = _square(origin, center_east_m, center_north_m, extent_m, resolution_m)
    dst_crs = _local_crs(origin)
    out = np.zeros((4, n, n), dtype=np.uint8)
    notes: list[str] = []
    if src.type == "xyz_tiles":
        E, N = np.meshgrid(east_axis[[0, -1]] + np.array([-1, 1]) * resolution_m,
                           north_axis[[0, -1]] + np.array([-1, 1]) * resolution_m)
        lat, lon, _ = geometry.enu_to_geodetic(E, N, 0.0, origin)
        mosaic, transform, wanted, found, z = _tile_mosaic(site, src, np.asarray(lat), np.asarray(lon))
        if found:
            _warp_into(mosaic, transform, "EPSG:3857", out, dst_transform, dst_crs)
        notes.append(f"{found} of {wanted} tiles at zoom {z} on disk")
    else:
        paths = file_paths(src)
        for p in paths:
            with rasterio.open(p) as ds:
                crs, transform = ds.crs, ds.transform
            rgba = _read_rgba(p)
            tmp = np.zeros_like(out)
            _warp_into(rgba, transform, crs, tmp, dst_transform, dst_crs)
            take = (out[3] < 128) & (tmp[3] >= 128)  # the first file wins where files overlap
            out[:, take] = tmp[:, take]
        notes.append(f"{len(paths)} file(s)")
    rgb = np.moveaxis(out[:3], 0, -1)[::-1].copy()  # rows south to north
    valid = (out[3] >= 128)[::-1].copy()
    rgb[~valid] = 0
    return Picture(src.name, src.name, rgb, valid, east_axis, north_axis, float(resolution_m),
                   src.attribution, src.license, notes)


# --- hillshade -------------------------------------------------------------------------------------


def horn_hillshade(ground_m: np.ndarray, dx_m: float, dy_m: float, azimuth_deg: float = SUN_AZIMUTH_DEG,
                   altitude_deg: float = SUN_ELEVATION_DEG, z_factor: float = 1.0) -> np.ndarray:
    """Shaded relief, 0 (dark) to 1 (lit), of a grid with rows from south to north.

    Slopes by Horn's weighted 3 by 3 differences (B. K. P. Horn, "Hill shading and the reflectance
    map", Proceedings of the IEEE 69(1), 14-47, 1981; written out in the GDAL gdaldem
    documentation, "hillshade", https://gdal.org/programs/gdaldem.html). Brightness is the
    Lambertian term, the cosine of the angle between the surface normal and the direction to the
    light (Horn 1981, section on the reflectance map). NaN ground gives NaN.
    """
    z = np.asarray(ground_m, dtype=np.float64) * z_factor
    p = np.pad(z, 1, mode="edge")
    # Horn: dz/dx = ((c + 2f + i) - (a + 2d + g)) / (8 dx), with a..i the 3 by 3 neighbourhood
    # read row by row. Rows here run south to north, so "up" in the kernel is +north.
    a, b, c = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]      # north row
    d, f = p[1:-1, :-2], p[1:-1, 2:]                   # middle row
    g, hh, i = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]  # south row
    dzdx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8.0 * dx_m)
    dzdy = ((a + 2 * b + c) - (g + 2 * hh + i)) / (8.0 * dy_m)
    az, alt = np.radians(azimuth_deg), np.radians(altitude_deg)
    light = np.array([np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)])  # east, north, up
    norm = np.sqrt(dzdx**2 + dzdy**2 + 1.0)
    shade = (-dzdx * light[0] - dzdy * light[1] + light[2]) / norm
    return np.clip(shade, 0.0, 1.0)


def ground_or_nan(dem, lat_deg, lon_deg) -> np.ndarray:
    """Ground heights from a terrain.Dem, NaN where no source covers a point.

    Dem.elevation_amsl_m raises for any uncovered point, which a square reaching past the data's
    edge always has, so this uses the Dem's own lookup that marks them instead (a private method;
    see the task rp1-3 report).
    """
    lat = np.asarray(lat_deg, dtype=np.float64)
    h, _which, shape = dem._lookup(lat, np.asarray(lon_deg, dtype=np.float64))
    return h.reshape(shape)


def ground_square(dem, site: SiteSpec, center_east_m: float, center_north_m: float, extent_m: float,
                  resolution_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(east axis, north axis, ground (n_north, n_east)) on a square of the site's local frame."""
    origin = GeoPoint(site.reference.lat_deg, site.reference.lon_deg, 0.0)
    east_axis, north_axis, _, _ = _square(origin, center_east_m, center_north_m, extent_m, resolution_m)
    return ground_square_axes(dem, site, east_axis, north_axis)


def ground_square_axes(dem, site: SiteSpec, east_axis, north_axis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(east axis, north axis, ground (n_north, n_east)) at the given positions of the site's local frame."""
    origin = GeoPoint(site.reference.lat_deg, site.reference.lon_deg, 0.0)
    east_axis, north_axis = np.asarray(east_axis, float), np.asarray(north_axis, float)
    ground = np.full((north_axis.size, east_axis.size), np.nan)
    for r0 in range(0, north_axis.size, 256):  # in blocks of rows, to bound the memory of the lookups
        E, N = np.meshgrid(east_axis, north_axis[r0:r0 + 256])
        lat, lon, _ = geometry.enu_to_geodetic(E, N, 0.0, origin)
        ground[r0:r0 + 256] = ground_or_nan(dem, lat, lon)
    return east_axis, north_axis, ground


def hillshade(dem, site: SiteSpec, center_east_m: float, center_north_m: float, extent_m: float,
              resolution_m: float = DEFAULT_HILLSHADE_RESOLUTION_M) -> Picture:
    """Shaded relief of the ground from a terrain.Dem (the site's elevation sources, in the order the
    Dem was opened with), on a square of the site's local frame, lit from SUN_AZIMUTH_DEG at
    SUN_ELEVATION_DEG. Gray, 0 to 255; invalid where there is no elevation data."""
    east_axis, north_axis, ground = ground_square(dem, site, center_east_m, center_north_m, extent_m, resolution_m)
    shade = horn_hillshade(ground, resolution_m, resolution_m)
    valid = np.isfinite(shade)
    gray = np.where(valid, np.round(255.0 * shade), 0).astype(np.uint8)
    label = f"hillshade ({resolution_m:g} m)"
    note = (f"Shaded relief at {resolution_m:g} m from elevation sources {', '.join(dem.source_names)}, lit from "
            f"azimuth {SUN_AZIMUTH_DEG:g} degrees at {SUN_ELEVATION_DEG:g} degrees above the horizon (Horn 1981).")
    return Picture("hillshade", label, np.repeat(gray[..., None], 3, axis=-1), valid, east_axis, north_axis,
                   float(resolution_m), "", "", [note])


# --- the offline check -----------------------------------------------------------------------------


def check_offline(site: SiteSpec) -> list[str]:
    """For each imagery source with data on disk, read a 500 m square at the site's reference point
    with the network blocked. One line per source. Raises if a source cannot be read."""
    from .maps.prefetch import offline

    lines = []
    with offline():
        for src in site.imagery_sources:
            if not has_data(site, src):
                lines.append(f"  {src.name}: nothing on disk")
                continue
            pic = resample(site, src, 0.0, 0.0, 500.0, 5.0)
            lines.append(f"  {src.name}: read with the network blocked; {100 * pic.valid.mean():.0f}% of a 500 m square "
                         f"at the reference point has imagery ({'; '.join(pic.notes)})")
    return lines
