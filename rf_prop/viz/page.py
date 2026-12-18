"""Build the offline viewer: one self-contained HTML file. Task w2-3.

The page holds plotly.js (from the plotly Python package), the data and the viewer's own script,
all inline. A Content-Security-Policy in the page forbids every network request, so the browser
itself enforces that the page works offline. Large arrays travel as base64 float32 (little
endian), which keeps NaN, the files' marker for "no value".

Backgrounds (task rp1-3, viz/basemap.py) travel as data URIs of WebP pictures, which the policy's
img-src data: allows, and the 3D drape's colors as base64 bytes, three per mesh vertex.
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import numpy as np
import xarray as xr

from . import basemap as basemap_mod
from . import core

_HERE = Path(__file__).resolve().parent
COMPONENTS = ("near_loss_db", "far_loss_db", "blend_weight", "rx_gain_direct_dbi")


def _b64(a) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")


def _list(a) -> list:
    return [float(x) if np.isfinite(x) else None for x in np.asarray(a, dtype=np.float64).ravel()]


def _attrs(ds: xr.Dataset) -> dict:
    out = {}
    for k, v in ds.attrs.items():
        if isinstance(v, np.ndarray):
            v = v.tolist()
        out[str(k)] = v if isinstance(v, str) else json.dumps(v, default=str) if isinstance(v, (list, dict)) else str(v)
    return out


def colorscale(name: str, n: int = 21) -> list:
    """A plotly colorscale sampled from the matplotlib colormap of the same name, so the page and
    the figures use exactly the same colors."""
    import matplotlib

    cmap = matplotlib.colormaps[name]
    return [[i / (n - 1), matplotlib.colors.to_hex(cmap(i / (n - 1)))] for i in range(n)]


def _file_entry(ds: xr.Dataset, label: str) -> dict:
    return {
        "label": label,
        "synthetic": core.is_synthetic(ds),
        "power": _b64(ds["received_power_dbm"].values),
        "ground": _b64(ds["ground_amsl_m"].values),
        "attrs": _attrs(ds),
    }


def _section_entry(sec: xr.Dataset, label: str, volume: xr.Dataset) -> dict:
    tag_id = str(sec.attrs.get("tag_id", ""))
    along = np.asarray(sec["along_m"].values, dtype=np.float64)
    notes = []
    tag_along_m, tag_height_agl_m = float(along[0]), 0.0
    ids = [str(x) for x in volume["tag_id"].values]
    if tag_id in ids:
        t = ids.index(tag_id)
        tag_height_agl_m = float(volume["tag_height_agl_m"].values[t])
        # Where along the line the tag is: the nearest section point to the tag's position, on a
        # local flat approximation (meters per degree of latitude 111 320; good to well under a
        # meter over a section's length, ample for placing a marker).
        lat = np.asarray(sec["lat_deg"].values, float)
        lon = np.asarray(sec["lon_deg"].values, float)
        tl, tn = float(volume["tag_lat_deg"].values[t]), float(volume["tag_lon_deg"].values[t])
        dy = (lat - tl) * 111_320.0
        dx = (lon - tn) * 111_320.0 * np.cos(np.radians(tl))
        k = int(np.argmin(np.hypot(dx, dy)))
        off = float(np.hypot(dx[k], dy[k]))
        tag_along_m = float(along[k])
        notes.append(f"Tag {tag_id} placed {tag_along_m:.0f} m along the section, the point nearest its position in the "
                     f"volume ({off:.0f} m from the line), at {tag_height_agl_m:g} m above the ground.")
    else:
        notes.append(f"The section file does not say where tag {tag_id} is and the volume has no tag of that name, "
                     "so the straight line is drawn from the start of the section at ground level.")
    return {
        "label": label,
        "tag_id": tag_id,
        "synthetic": core.is_synthetic(sec),
        "along_m": _list(along),
        "levels_m": _list(core.level_values(sec)),
        "levels": _levels_entry(sec),
        "power": _b64(sec["received_power_dbm"].values),
        "components": {c: _b64(sec[c].values) for c in COMPONENTS if c in sec.variables},
        "ground_amsl_m": _list(sec["ground_amsl_m"].values),
        "clutter_height_m": _list(sec["clutter_height_m"].values),
        "tag_along_m": tag_along_m,
        "tag_height_agl_m": tag_height_agl_m,
        "notes": notes,
        "attrs": _attrs(sec),
    }


def _levels_entry(ds: xr.Dataset) -> dict:
    """What the file's levels are: kind "height_agl" or "altitude_amsl", and for altitudes the
    reference (reference_amsl_m, height_reference)."""
    out = {"kind": "altitude_amsl" if core.is_altitude(ds) else "height_agl"}
    if core.is_altitude(ds):
        out["reference_amsl_m"] = float(ds.attrs["reference_amsl_m"])
        out["height_reference"] = str(ds.attrs.get("height_reference", ""))
    return out


def _backgrounds_entry(bg: basemap_mod.Backgrounds | None) -> dict:
    if bg is None:
        return {"layers": [], "initial": "relief", "drape": None, "notes": []}
    drape = None
    if bg.layers and bg.drape_ground_m is not None:
        drape = {
            "east_m": _list(bg.drape_east_m), "north_m": _list(bg.drape_north_m), "resolution_m": bg.drape_resolution_m,
            "ground": _b64(bg.drape_ground_m),
            "colors": {l.name: base64.b64encode(np.ascontiguousarray(
                np.where(l.drape_valid[..., None], l.drape_rgb, 160), dtype=np.uint8).tobytes()).decode("ascii")
                for l in bg.layers if l.drape_rgb is not None},
        }
    return {
        "layers": [{"name": l.name, "label": l.label, "attribution": l.attribution, "license": l.license, "notes": l.notes,
                    "images": [{k: v for k, v in im.items() if k != "bytes"} for im in l.images]} for l in bg.layers],
        "initial": bg.initial, "drape": drape, "notes": bg.notes,
    }


def _pulses_entry(p: core.Pulses, volume: xr.Dataset) -> dict:
    to_grid = core.LatLonToGrid.fit(volume)
    east, north = to_grid(p.lat_deg, p.lon_deg)
    flights = sorted(set(p.flight_id))
    tags = sorted(set(p.tag_name))
    e = np.asarray(volume["east_m"].values, float)
    n = np.asarray(volume["north_m"].values, float)
    inside = (east >= e[0]) & (east <= e[-1]) & (north >= n[0]) & (north <= n[-1])
    has_signal = bool(np.isfinite(p.signal_dbm_per_hz).any())

    def rng(v):
        v = v[np.isfinite(v)]
        return [float(np.floor(np.percentile(v, 1))), float(np.ceil(np.percentile(v, 99)))] if v.size else [0.0, 1.0]

    summary = (f"{len(east):,} pulses from {Path(p.source).name}, {int(inside.sum()):,} of them over the volume's grid. "
               "Positions are the drone's as logged, placed on the grid by a fit to the file's own latitude and "
               f"longitude grid (largest miss {to_grid.max_residual_m:.2g} m). Colors show the measured signal density, "
               "SNR plus the logged noise density, in dBm/Hz at the receiver input (validation/cumbria/README.md); "
               "this is not the same unit as the predicted power. " + " ".join(p.notes))
    return {
        "east_m": _list(east), "north_m": _list(north), "amsl_m": _list(p.amsl_m),
        "signal_dbm_per_hz": _list(p.signal_dbm_per_hz), "snr_db": _list(p.snr_db),
        "flight": [flights.index(f) for f in p.flight_id], "flights": flights,
        "tag": [tags.index(t) for t in p.tag_name], "tag_names": tags,
        "utc": p.utc_time, "has_signal": has_signal,
        "range_signal": rng(p.signal_dbm_per_hz), "range_snr": rng(p.snr_db),
        "summary": summary,
    }


def build_page(volume: xr.Dataset, *, sections=(), pulses: core.Pulses | None = None,
               compare: xr.Dataset | None = None, title: str = "signal volume",
               volume_label: str = "volume", compare_label: str = "second volume",
               section_labels=None, backgrounds: basemap_mod.Backgrounds | None = None) -> str:
    """Return the viewer's HTML for one volume, optional sections, measured pulses, and an
    optional second volume for a difference view (refused, GridMismatchError, unless both share
    their grid). backgrounds (basemap.build) are drawn under the signal; without them the map
    shows relief from the volume's own ground heights, as before."""
    if compare is not None:
        core.check_same_grid(volume, compare)
    files = [_file_entry(volume, volume_label)]
    if compare is not None:
        files.append(_file_entry(compare, compare_label))
    tag_amsl = core.tag_amsl_m(volume)
    tags = [{
        "id": str(volume["tag_id"].values[i]),
        "east_m": float(volume["tag_east_m"].values[i]), "north_m": float(volume["tag_north_m"].values[i]),
        "amsl_m": float(tag_amsl[i]), "lat_deg": float(volume["tag_lat_deg"].values[i]),
        "lon_deg": float(volume["tag_lon_deg"].values[i]),
    } for i in range(volume.sizes["tag"])]
    relief = core.hillshade(volume["ground_amsl_m"].values, volume["east_m"].values, volume["north_m"].values)
    ranges = {"power": list(core.power_range_dbm(volume["received_power_dbm"].values))}
    if compare is not None:
        ranges["diff"] = core.difference_range_db(compare["received_power_dbm"].values - volume["received_power_dbm"].values)
    section_labels = list(section_labels or [f"section {i + 1}" for i in range(len(sections))])
    data = {
        "title": title,
        "grid": {"east_m": _list(volume["east_m"].values), "north_m": _list(volume["north_m"].values),
                 "levels_m": _list(core.level_values(volume))},
        "levels": _levels_entry(volume),
        "backgrounds": _backgrounds_entry(backgrounds),
        "tags": tags,
        "relief": _b64(relief),
        "files": files,
        "ranges": ranges,
        "colorscales": {"power": colorscale(core.POWER_COLORSCALE), "diff": colorscale(core.DIFFERENCE_COLORSCALE),
                        "measured": colorscale(core.MEASURED_COLORSCALE)},
        "sections": [_section_entry(s, lab, volume) for s, lab in zip(sections, section_labels)],
        "pulses": _pulses_entry(pulses, volume) if pulses is not None else None,
        "page_notes": ("Built by rf_prop's viewer. Everything this page shows is inside this one file; it "
                       "makes no network request and works offline. The relief background is computed from the volume's "
                       "stored ground heights (Horn 1981); the hillshade background from the site's elevation data at "
                       "finer spacing, lit from the north-west (azimuth 315 degrees) at 45 degrees (Horn 1981). Colors: "
                       "viridis for power, ColorBrewer RdBu for differences, plasma for measured pulses, all readable with "
                       "the common color vision deficiencies."),
    }
    # JSON inside a script element: escape "<" so no text in the files can close the element.
    data_json = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    from plotly.offline import get_plotlyjs

    plotly_js = get_plotlyjs()
    if re.search(r"</script", plotly_js, re.IGNORECASE):  # would end the element early
        raise RuntimeError("the bundled plotly.js contains '</script'; it cannot be inlined as is")
    parts = {
        "TITLE": _html_escape(title),
        "CSS": (_HERE / "viewer.css").read_text(),
        "DATA": data_json,
        "PLOTLY": plotly_js,
        "APP": (_HERE / "viewer.js").read_text(),
    }
    template = (_HERE / "viewer.html").read_text()
    return re.sub(r"\{\{([A-Z]+)\}\}", lambda m: parts[m.group(1)], template)


def _html_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
