"""GeoTIFF and KMZ slices of a signal volume file. Read from the file only, never recomputed.

GeoTIFF: one file per tag and level, on the volume's own grid (no resampling), float32 dBm. The
map projection is the ellipsoidal orthographic projection centered on the site's reference point,
whose x and y are the volume's east_m and north_m (volume.orthographic_proj4). QGIS and GDAL read
it as is. NaN is nodata. -inf (an exact null of the ideal antenna pattern, docs/INTERFACES.md
section 6, rule 8) is written as nodata too, because a GIS cannot color -inf; the count is in the
file's metadata.

KMZ for Google Earth: the tags as placemarks, then one folder per tag holding one image overlay
per height, as a radio folder so one height shows at a time, and a color legend in dBm on screen.
Google Earth overlays must be latitude-longitude rectangles, so each slice is resampled to
WGS84 degrees by nearest neighbor (rasterio.warp.reproject) for the KMZ only.
"""

from __future__ import annotations

import io
import logging
import math
import struct
import zipfile
import zlib
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import rasterio
import rasterio.warp
import xarray as xr
from rasterio.enums import Resampling
from rasterio.transform import from_origin

from ..io import signal_files
from .volume import orthographic_proj4

log = logging.getLogger(__name__)

# The viridis colormap (S. van der Walt and N. Smith, matplotlib 2.0, 2015; public domain, CC0),
# sampled at 11 evenly spaced points, interpolated linearly between them.
_VIRIDIS = np.array([
    (68, 1, 84), (72, 36, 117), (65, 68, 135), (53, 95, 141), (42, 120, 142), (33, 145, 140),
    (34, 168, 132), (68, 191, 112), (122, 209, 81), (189, 223, 38), (253, 231, 37),
], dtype=np.float64)


def colorize(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """RGBA uint8 image of values on the viridis scale from lo to hi; non-finite values transparent."""
    v = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(v)
    x = np.clip((np.where(finite, v, lo) - lo) / (hi - lo), 0.0, 1.0) * (len(_VIRIDIS) - 1)
    i = np.minimum(np.floor(x).astype(int), len(_VIRIDIS) - 2)
    f = (x - i)[..., None]
    rgb = _VIRIDIS[i] * (1 - f) + _VIRIDIS[i + 1] * f
    rgba = np.zeros(v.shape + (4,), dtype=np.uint8)
    rgba[..., :3] = np.round(rgb).astype(np.uint8)
    rgba[..., 3] = np.where(finite, 255, 0)
    return rgba


def png_bytes(rgba: np.ndarray) -> bytes:
    """Encode an (h, w, 4) uint8 array as PNG (W3C PNG specification, 2nd edition, 2003)."""
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[r].tobytes() for r in range(h))  # filter type 0 on every row

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)  # 8 bits, color type 6 (RGBA)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


# A 5 by 7 pixel font for the legend's labels: only the characters it needs.
_FONT = {
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "d": ("00001", "00001", "01101", "10011", "10001", "10001", "01111"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "m": ("00000", "00000", "11010", "10101", "10101", "10101", "10101"),
    " ": ("00000",) * 7,
}


def _draw_text(img: np.ndarray, text: str, x: int, y: int, scale: int = 2) -> None:
    for c in text:
        for r, bits in enumerate(_FONT[c]):
            for k, b in enumerate(bits):
                if b == "1":
                    img[y + r * scale : y + (r + 1) * scale, x + k * scale : x + (k + 1) * scale, :3] = 0
                    img[y + r * scale : y + (r + 1) * scale, x + k * scale : x + (k + 1) * scale, 3] = 255
        x += 6 * scale


def legend_png(lo: float, hi: float, step: float) -> bytes:
    """A vertical color bar from lo (bottom) to hi (top) with labels every step dBm."""
    bar_h, bar_w, top, left = 256, 24, 30, 8
    w, h = 110, bar_h + top + 16
    img = np.zeros((h, w, 4), dtype=np.uint8)
    img[..., :3] = 255
    img[..., 3] = 210
    _draw_text(img, "dBm", left, 8)
    ramp = np.linspace(hi, lo, bar_h)[:, None].repeat(bar_w, 1)
    img[top : top + bar_h, left : left + bar_w] = colorize(ramp, lo, hi)
    v = math.ceil(lo / step) * step
    while v <= hi + 1e-9:
        y = top + int(round((hi - v) / (hi - lo) * (bar_h - 1)))
        img[y, left + bar_w : left + bar_w + 5, :3] = 0
        _draw_text(img, f"{v:.0f}", left + bar_w + 8, max(0, min(h - 14, y - 7)))
        v += step
    return png_bytes(img)


def color_range(values: np.ndarray) -> tuple[float, float, float]:
    """(lo, hi, label step) in dBm: the 2nd to 99.5th percentile of the finite values, out to 10 dB."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return -150.0, -50.0, 10.0
    lo = math.floor(np.percentile(v, 2) / 10.0) * 10.0
    hi = math.ceil(np.percentile(v, 99.5) / 10.0) * 10.0
    if hi <= lo:
        hi = lo + 10.0
    step = 10.0 if hi - lo <= 80 else 20.0
    return lo, hi, step


def _heights(ds: xr.Dataset, height_m: float | None) -> list[int]:
    """Indices of the levels to export: all, or the one height_m names.

    For altitude levels height_m may be an altitude above sea level or, failing that, a height above
    the file's reference.
    """
    hs = ds[signal_files.level_coord(ds)].values
    if height_m is None:
        return list(range(hs.size))
    choices = [(hs, 1e-6)]
    if signal_files.level_kind(ds) == "altitude_amsl":
        # Altitudes are named to 0.1 m (level_name), so match them to half of that.
        choices = [(hs, 0.05), (hs - float(ds.attrs["reference_amsl_m"]), 1e-6)]
    for c, tol in choices:
        k = int(np.argmin(np.abs(c - height_m)))
        if abs(c[k] - height_m) <= tol:
            return [k]
    if len(choices) == 1:
        raise ValueError(f"height_m: {height_m} m is not in the volume; it has {list(map(float, hs))}")
    raise ValueError(f"height_m: {height_m} m is not in the volume; its altitudes are {[round(float(v), 1) for v in hs]} m "
                     f"above sea level, {[round(float(v), 3) for v in choices[1][0]]} m above its reference")


def level_name(ds: xr.Dataset, k: int) -> tuple[str, str]:
    """(file name part, words) for level k: ("60m_agl", "60 m above ground") or
    ("229.9m_amsl", "229.9 m above sea level (60 m above the highest ground)"), altitudes to 0.1 m."""
    v = float(ds[signal_files.level_coord(ds)].values[k])
    if signal_files.level_kind(ds) == "height_agl":
        return f"{v:g}m_agl", f"{v:g} m above ground"
    h = v - float(ds.attrs["reference_amsl_m"])
    ref = "the highest ground" if ds.attrs.get("height_reference") == "highest_ground" else "the reference"
    return f"{v:.1f}m_amsl", f"{v:.1f} m above sea level ({h:g} m above {ref})"


def _grid_transform(ds: xr.Dataset):
    east = ds["east_m"].values
    north = ds["north_m"].values
    s_e = float(east[1] - east[0]) if east.size > 1 else float(ds.attrs.get("grid_spacing_m", 1.0))
    s_n = float(north[1] - north[0]) if north.size > 1 else s_e
    # Rows run north to south in a GeoTIFF; cell centers sit on the grid points.
    return from_origin(float(east[0]) - s_e / 2, float(north[-1]) + s_n / 2, s_e, s_n)


def _crs(ds: xr.Dataset) -> str:
    return orthographic_proj4(float(ds.attrs["reference_lat_deg"]), float(ds.attrs["reference_lon_deg"]))


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in text)


def write_geotiffs(ds: xr.Dataset, out_dir: Path, height_m: float | None = None, source_name: str = "") -> list[Path]:
    """One GeoTIFF per tag and height. Returns the paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    transform = _grid_transform(ds)
    crs = _crs(ds)
    paths = []
    p = ds["received_power_dbm"].values
    altitude = signal_files.level_kind(ds) == "altitude_amsl"
    for t, tag_id in enumerate(ds["tag_id"].values):
        for k in _heights(ds, height_m):
            h = float(ds[signal_files.level_coord(ds)].values[k])
            part, words = level_name(ds, k)
            slice_ = p[t, k][::-1].astype(np.float32)  # north up
            n_null = int(np.isneginf(slice_).sum())
            slice_[~np.isfinite(slice_)] = np.nan
            path = out_dir / f"{_slug(str(tag_id))}_{part}.tif"
            level_tags = ({"altitude_amsl_m": f"{h!r}", "reference_amsl_m": f"{float(ds.attrs['reference_amsl_m'])!r}",
                           "height_reference": str(ds.attrs.get("height_reference", "")),
                           "height_above_reference_m": f"{h - float(ds.attrs['reference_amsl_m']):g}"}
                          if altitude else {"height_agl_m": f"{h:g}"})
            with rasterio.open(path, "w", driver="GTiff", width=slice_.shape[1], height=slice_.shape[0], count=1,
                               dtype="float32", crs=crs, transform=transform, nodata=float("nan"),
                               compress="deflate") as dst:
                dst.write(slice_, 1)
                dst.update_tags(
                    units="dBm", quantity="median received power at the receiver input", tag_id=str(tag_id),
                    **level_tags, height_note=ds.attrs.get("height_note", ""),
                    source_volume=source_name, scenario_name=str(ds.attrs.get("scenario_name", "")),
                    code_version=str(ds.attrs.get("code_version", "")), created_utc=str(ds.attrs.get("created_utc", "")),
                    attitude=str(ds.attrs.get("attitude", "")),
                    pattern_nulls_written_as_nodata=str(n_null),
                )
                dst.set_band_description(1, f"received_power_dbm, tag {tag_id}, {words}")
            paths.append(path)
    return paths


def _to_lonlat(values: np.ndarray, ds: xr.Dataset) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Resample one north-up slice to a WGS84 grid of about the same spacing. (array, (w, s, e, n))."""
    src_transform = _grid_transform(ds)
    lat = ds["lat_deg"].values
    lon = ds["lon_deg"].values
    s = float(src_transform.a)
    dlat = s / 111_320.0
    dlon = s / (111_320.0 * math.cos(math.radians(float(np.mean(lat)))))
    west, east = float(lon.min()) - dlon, float(lon.max()) + dlon
    south, north = float(lat.min()) - dlat, float(lat.max()) + dlat
    w = max(1, int(math.ceil((east - west) / dlon)))
    h = max(1, int(math.ceil((north - south) / dlat)))
    dst = np.full((h, w), np.nan, dtype=np.float32)
    rasterio.warp.reproject(
        source=values.astype(np.float32), destination=dst, src_transform=src_transform, src_crs=_crs(ds),
        src_nodata=np.nan, dst_transform=from_origin(west, north, (east - west) / w, (north - south) / h),
        dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.nearest,
    )
    return dst, (west, south, east, north)


def write_kmz(ds: xr.Dataset, path: Path, height_m: float | None = None) -> Path:
    """One KMZ: tags as placemarks, each height a layer per tag, legend in dBm."""
    p = ds["received_power_dbm"].values
    ks = _heights(ds, height_m)
    lo, hi, step = color_range(p[:, ks])
    files: dict[str, bytes] = {"legend.png": legend_png(lo, hi, step)}
    name = escape(str(ds.attrs.get("scenario_name", "signal volume")))
    kml = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<kml xmlns="http://www.opengis.net/kml/2.2">',
        "<Document>",
        f"<name>{name}: median received power</name>",
        "<description>" + escape(
            f"Median received power at the receiver input, dBm, from rf_prop ({ds.attrs.get('code_version', '')}), "
            f"created {ds.attrs.get('created_utc', '')}. Drone {ds.attrs.get('attitude', 'level, heading north')}. "
            + ("Heights are the drone antenna's height above the ground below it. " if signal_files.level_kind(ds) == "height_agl"
               else "Levels are the drone antenna's altitude above mean sea level (EGM2008), the same everywhere; blank "
               "where a level is less than 1 m above the ground. ")
            + "Colors run from "
            f"{lo:.0f} dBm (dark purple) to {hi:.0f} dBm (yellow); lower values are dark purple too; blank cells "
            "were not computed, have no elevation data, or fall in the antenna's null.") + "</description>",
        '<Style id="radio"><ListStyle><listItemType>radioFolder</listItemType></ListStyle></Style>',
        '<ScreenOverlay><name>Legend (dBm)</name><Icon><href>legend.png</href></Icon>'
        '<overlayXY x="0" y="0" xunits="fraction" yunits="fraction"/>'
        '<screenXY x="10" y="30" xunits="pixels" yunits="pixels"/>'
        '<size x="0" y="0" xunits="pixels" yunits="pixels"/></ScreenOverlay>',
        "<Folder><name>Tags</name>",
    ]
    for t, tag_id in enumerate(ds["tag_id"].values):
        kml.append(
            f"<Placemark><name>{escape(str(tag_id))}</name><Point><coordinates>"
            f"{float(ds['tag_lon_deg'].values[t])!r},{float(ds['tag_lat_deg'].values[t])!r},0</coordinates></Point></Placemark>"
        )
    kml.append("</Folder>")
    for t, tag_id in enumerate(ds["tag_id"].values):
        kml.append(f'<Folder><name>{escape(str(tag_id))}: received power</name><styleUrl>#radio</styleUrl>')
        for n, k in enumerate(ks):
            part, words = level_name(ds, k)
            img, (w, s, e, nn) = _to_lonlat(p[t, k][::-1], ds)
            # Height above ground keeps its old image name; an altitude level is named with "amsl".
            fname = f"{_slug(str(tag_id))}_{part.removesuffix('_agl')}.png"
            files[fname] = png_bytes(colorize(img, lo, hi))
            kml.append(
                f"<GroundOverlay><name>{escape(words)}</name><visibility>{1 if n == 0 else 0}</visibility>"
                f"<color>c0ffffff</color><Icon><href>{fname}</href></Icon>"
                f"<LatLonBox><north>{nn!r}</north><south>{s!r}</south><east>{e!r}</east><west>{w!r}</west></LatLonBox>"
                "</GroundOverlay>"
            )
        kml.append("</Folder>")
    kml += ["</Document>", "</kml>"]
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("doc.kml", "\n".join(kml))  # Google Earth reads the first .kml in the archive
        for fname, data in files.items():
            z.writestr(fname, data)
    path.write_bytes(buf.getvalue())
    return path


def export(volume_path: str | Path, out_dir: str | Path | None = None, height_m: float | None = None) -> list[Path]:
    """GeoTIFFs and one KMZ from a volume file. Default folder: <volume folder>/export/."""
    volume_path = Path(volume_path)
    ds = signal_files.read(volume_path)
    if ds.attrs.get("uavrt_sim_schema") != signal_files.VOLUME_SCHEMA:
        raise ValueError(f"{volume_path} is not a signal volume file")
    out = Path(out_dir) if out_dir is not None else volume_path.parent / "export"
    paths = write_geotiffs(ds, out, height_m, source_name=str(volume_path))
    paths.append(write_kmz(ds, out / f"{_slug(str(ds.attrs.get('scenario_name', volume_path.stem)))}.kmz", height_m))
    return paths
