"""Background maps for the viewer page: hillshade and imagery under the signal. Task rp1-3.

For each transmitter's square (the volume's extent_m, centered on it) the page embeds one picture
per background, compressed (WebP, lossy, with transparency where there is no data), drawn under
the signal colors on the map. For the 3D view the same backgrounds are sampled onto a mesh over
the volume's grid (DRAPE_MAX_VERTICES_PER_SIDE vertices a side at most, never finer than
DRAPE_MIN_RESOLUTION_M), with the ground from the site's elevation data at that mesh, and the
page draws it as a Plotly mesh3d with one color per vertex (Plotly has no textures).

The site comes from the volume file's own copy of the site file text (or a site file given
instead, for volumes made before a site listed imagery), and its elevation sources in the
volume's elevation_order. Everything is read from disk with the network blocked
(maps.prefetch.offline): a background whose data is not on disk is left out with a note.
"""

from __future__ import annotations

import base64
import io
import logging
import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import xarray as xr

from .. import imagery
from ..scenario import ScenarioError, SiteSpec, load_site

log = logging.getLogger(__name__)

DEFAULT_RESOLUTION_M = 2.0
DRAPE_MIN_RESOLUTION_M = 10.0
DRAPE_MAX_VERTICES_PER_SIDE = 250
WEBP_QUALITY = 80


class BasemapError(ValueError):
    """The background asked for cannot be drawn (unknown name, or nothing on disk)."""


@dataclass
class Layer:
    """One background: a picture per transmitter square and its colors on the 3D mesh."""

    name: str
    label: str
    attribution: str
    license: str
    notes: list[str]
    images: list[dict]  # {"src": data URI, "west_m", "north_m" (top edge), "width_m", "height_m", "px"}
    drape_rgb: np.ndarray | None = None  # (n_north, n_east, 3) uint8 on the drape mesh, 0 where invalid
    drape_valid: np.ndarray | None = None


@dataclass
class Backgrounds:
    layers: list[Layer] = field(default_factory=list)
    initial: str = "relief"  # a layer's name, "relief" (the volume's own ground) or "none"
    drape_east_m: np.ndarray | None = None
    drape_north_m: np.ndarray | None = None
    drape_ground_m: np.ndarray | None = None
    drape_resolution_m: float = 0.0
    notes: list[str] = field(default_factory=list)


# --- the site --------------------------------------------------------------------------------------


def site_for_volume(ds: xr.Dataset, site_path: str | Path | None = None) -> SiteSpec | None:
    """The volume's site: from site_path if given, else from the site file text the volume carries.
    None when the volume has no readable site text (a synthetic file or a site built in code)."""
    if site_path is not None:
        return load_site(site_path)
    text = str(ds.attrs.get("site_yaml", ""))
    if not text.strip() or text.lstrip().startswith("# synthetic") or "site built in code" in text:
        return None
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "site.yaml"
        p.write_text(text, encoding="utf-8")
        try:
            return load_site(p)
        except ScenarioError as e:
            log.warning("the volume's site file text could not be read: %s", e)
            return None


def elevation_names(ds: xr.Dataset, site: SiteSpec) -> list[str]:
    """The volume's elevation order, keeping the names this site offers; else the site's default."""
    offered = {s.name for s in site.elevation_sources}
    names = [n for n in str(ds.attrs.get("elevation_order", "")).split(",") if n in offered]
    return names or list(site.default_elevation)


def squares(ds: xr.Dataset) -> list[tuple[float, float, float]]:
    """(center east, center north, side) of each transmitter's square, meters in the local frame.

    A file without extent_m (a synthetic one) gets one square over its whole grid."""
    e, n = ds["east_m"].values, ds["north_m"].values
    if "extent_m" in ds.attrs:
        side = float(ds.attrs["extent_m"])
        return [(float(te), float(tn), side) for te, tn in zip(ds["tag_east_m"].values, ds["tag_north_m"].values)]
    return [((e[0] + e[-1]) / 2.0, (n[0] + n[-1]) / 2.0, float(max(e[-1] - e[0], n[-1] - n[0])) or 1.0)]


# --- encoding ----------------------------------------------------------------------------------------


def encode_picture(pic: imagery.Picture) -> tuple[str, int]:
    """A data URI of the picture, north up, lossy WebP with transparency where it has no data.
    Returns (URI, bytes of the image)."""
    from PIL import Image

    rgba = np.concatenate([pic.rgb, np.where(pic.valid, 255, 0).astype(np.uint8)[..., None]], axis=-1)[::-1]
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgba), "RGBA").save(buf, format="WEBP", quality=WEBP_QUALITY, method=6)
    data = buf.getvalue()
    return "data:image/webp;base64," + base64.b64encode(data).decode("ascii"), len(data)


def _image_entry(pic: imagery.Picture) -> dict:
    src, nbytes = encode_picture(pic)
    r = pic.resolution_m
    return {"src": src, "west_m": float(pic.east_m[0] - r / 2), "north_m": float(pic.north_m[-1] + r / 2),
            "width_m": float(pic.east_m.size * r), "height_m": float(pic.north_m.size * r), "px": int(pic.east_m.size),
            "bytes": nbytes}


# --- the 3D drape -----------------------------------------------------------------------------------


def drape_axes(ds: xr.Dataset) -> tuple[np.ndarray, np.ndarray, float]:
    """Mesh positions over the volume's grid: at least DRAPE_MIN_RESOLUTION_M apart and at most
    DRAPE_MAX_VERTICES_PER_SIDE a side."""
    e, n = ds["east_m"].values.astype(float), ds["north_m"].values.astype(float)
    span = max(e[-1] - e[0], n[-1] - n[0], 1.0)
    res = max(DRAPE_MIN_RESOLUTION_M, span / (DRAPE_MAX_VERTICES_PER_SIDE - 1))
    res = math.ceil(res)  # whole meters, for a readable statement on the page
    ea = np.arange(e[0], e[-1] + 1e-6, res)
    na = np.arange(n[0], n[-1] + 1e-6, res)
    return ea, na, float(res)


def _sample(pics: list[imagery.Picture], east: np.ndarray, north: np.ndarray, res_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Colors of the pictures at mesh points, each the mean over a drape cell (a box filter of the
    cell's width, then the nearest pixel), the first picture covering a point winning."""
    from scipy.ndimage import uniform_filter

    E, N = np.meshgrid(east, north)
    rgb = np.zeros(E.shape + (3,), dtype=np.uint8)
    valid = np.zeros(E.shape, dtype=bool)
    for pic in pics:
        k = max(1, int(round(res_m / pic.resolution_m)))
        v = pic.valid.astype(float)
        vs = uniform_filter(v, size=k, mode="nearest")
        cs = np.stack([uniform_filter(pic.rgb[..., c] * v, size=k, mode="nearest") for c in range(3)], axis=-1)
        r = pic.resolution_m
        j = np.floor((E - (pic.east_m[0] - r / 2)) / r).astype(int)
        i = np.floor((N - (pic.north_m[0] - r / 2)) / r).astype(int)
        inside = (i >= 0) & (i < pic.north_m.size) & (j >= 0) & (j < pic.east_m.size) & ~valid
        ii, jj = i[inside], j[inside]
        ok = vs[ii, jj] > 0.5
        sel = np.flatnonzero(inside.ravel())[ok]
        rgb.reshape(-1, 3)[sel] = np.round(cs[ii[ok], jj[ok]] / vs[ii[ok], jj[ok], None]).astype(np.uint8)
        valid.ravel()[sel] = True
    return rgb, valid


# --- building --------------------------------------------------------------------------------------


def choices(site: SiteSpec | None) -> list[str]:
    return ([s.name for s in site.imagery_sources] if site is not None else []) + ["hillshade", "none"]


def build(ds: xr.Dataset, basemap: str | None = None, resolution_m: float = DEFAULT_RESOLUTION_M,
          site: SiteSpec | None = None) -> Backgrounds:
    """The backgrounds to embed for a volume.

    basemap: an imagery source's name, "hillshade", "none", or None for the default (the first
    imagery source with data on disk, else the hillshade). The hillshade is embedded whenever a
    background is, and the chosen imagery (or the first with data) beside it, so the page can switch.
    """
    from ..maps.prefetch import offline

    out = Backgrounds()
    if basemap is not None and basemap not in choices(site):
        raise BasemapError(f"--basemap {basemap!r}: choose one of {choices(site)}"
                           + ("" if site is not None else " (the volume carries no site file; give one with --site)"))
    if basemap == "none":
        out.initial = "none"
        return out
    if site is None:
        out.notes.append("No site file, so no hillshade or imagery: the map shows relief from the volume's own ground heights.")
        return out
    with_data = [s for s in site.imagery_sources if imagery.has_data(site, s)]
    if basemap not in (None, "hillshade") and basemap not in {s.name for s in with_data}:
        raise BasemapError(f"--basemap {basemap!r}: nothing of that imagery is on disk; run `rf-prop prefetch` on the "
                           "site or scenario first")
    pick = next((s for s in with_data if s.name == basemap), with_data[0] if with_data else None)
    sq = squares(ds)
    ea, na, dres = drape_axes(ds)
    out.drape_east_m, out.drape_north_m, out.drape_resolution_m = ea, na, dres

    dem = None
    with offline():
        try:
            from ..terrain import Dem

            dem = Dem.from_site(site, elevation_names(ds, site))
        except Exception as e:  # anything missing or refused: draw without a hillshade
            out.notes.append(f"No hillshade: the elevation data could not be opened offline ({type(e).__name__}: {e}).")
        if dem is not None:
            pics = [imagery.hillshade(dem, site, ce, cn, side, resolution_m) for ce, cn, side in sq]
            out.layers.append(_layer(pics, ea, na, dres))
            _, _, out.drape_ground_m = imagery.ground_square_axes(dem, site, ea, na)
        if pick is not None:
            pics = [imagery.resample(site, pick, ce, cn, side, resolution_m) for ce, cn, side in sq]
            out.layers.append(_layer(pics, ea, na, dres))
    if out.drape_ground_m is None and out.layers:
        out.drape_ground_m = _volume_ground_at(ds, ea, na)
        out.notes.append("The 3D background lies on the volume's own ground heights, interpolated.")
    names = [l.name for l in out.layers]
    want = basemap or (pick.name if pick is not None else "hillshade")
    out.initial = want if want in names else (names[0] if names else "relief")
    return out


def _volume_ground_at(ds: xr.Dataset, ea: np.ndarray, na: np.ndarray) -> np.ndarray:
    from scipy.interpolate import RegularGridInterpolator

    f = RegularGridInterpolator((ds["north_m"].values, ds["east_m"].values), ds["ground_amsl_m"].values.astype(float),
                                bounds_error=False, fill_value=np.nan)
    N, E = np.meshgrid(na, ea, indexing="ij")
    return f(np.stack([N, E], axis=-1))


def _layer(pics: list[imagery.Picture], ea, na, dres) -> Layer:
    p0 = pics[0]
    rgb, valid = _sample(pics, ea, na, dres)
    notes = list(dict.fromkeys(n for p in pics for n in p.notes))
    return Layer(p0.name, p0.label if p0.name == "hillshade" else f"{p0.name} imagery", p0.attribution, p0.license,
                 notes, [_image_entry(p) for p in pics], rgb, valid)
