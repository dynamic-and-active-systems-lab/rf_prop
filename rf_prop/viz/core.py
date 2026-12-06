"""Computations shared by the browser viewer and the paper figures. Task w2-3.

Volumes store received power on levels of constant height above the ground below the drone
(docs/INTERFACES.md section 7). Every other height reference is derived here, one column at a
time, by linear interpolation in dB between the two stored levels that bracket the wanted height.
Outside the stored band a column gives NaN: nothing is ever extrapolated. The page's JavaScript
(`viewer.js`, `columnInterp`) does the same arithmetic for its slices; `tests/test_viz_js.py`
runs both on the same columns and checks that they agree.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import xarray as xr

HEIGHT_REFERENCES = ("agl", "tag", "amsl")
"""Height references a view can use: above the ground below the drone (the stored levels), above
the tag, above mean sea level."""

POWER_COLORSCALE = "viridis"
"""Received power. Perceptually uniform and readable with the common color vision deficiencies
(van der Walt and Smith, "mpl colormaps", 2015, https://bids.github.io/colormap/)."""

DIFFERENCE_COLORSCALE = "RdBu_r"
"""Differences, centered on 0 dB. ColorBrewer's RdBu, which ColorBrewer marks as safe for color
vision deficiencies (Brewer, https://colorbrewer2.org, scheme RdBu); reversed so red is stronger."""

MEASURED_COLORSCALE = "plasma"
"""Measured pulses. A second perceptually uniform scale from the same family as viridis, so the
pulses stand apart from the predicted map beneath them."""


class GridMismatchError(ValueError):
    """Two volumes cannot be differenced because they are not on the same grid."""


# --- heights -------------------------------------------------------------------------------------


def level_heights_amsl_m(ds: xr.Dataset) -> np.ndarray:
    """Height above mean sea level of every stored point, shape (height_agl, north, east)."""
    ground = np.asarray(ds["ground_amsl_m"].values, dtype=np.float64)
    h = np.asarray(ds["height_agl_m"].values, dtype=np.float64)
    return ground[None, :, :] + h[:, None, None]


def tag_amsl_m(ds: xr.Dataset) -> np.ndarray:
    """Height above mean sea level of each tag: its ground height plus its height above ground."""
    return np.asarray(ds["tag_ground_amsl_m"].values, dtype=np.float64) + np.asarray(
        ds["tag_height_agl_m"].values, dtype=np.float64
    )


def column_interp(levels_amsl_m: np.ndarray, values: np.ndarray, target_amsl_m) -> np.ndarray:
    """Interpolate each column to a height above sea level, NaN outside its stored band.

    levels_amsl_m: (H, ...) heights above sea level of the stored levels, increasing along axis 0
    in every column. values: (..., H, ...) with the same trailing shape, the level axis being the
    one just before the trailing (column) dimensions. target_amsl_m: a scalar or an array that
    broadcasts against one level, levels_amsl_m[0].

    Linear in dB between the two levels that bracket the target. A target exactly on the lowest
    or highest level returns that level's value; anything outside the band returns NaN.
    """
    z = np.asarray(levels_amsl_m, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    n_levels = z.shape[0]
    col_shape = z.shape[1:]
    if v.shape[v.ndim - z.ndim :] != z.shape:
        raise ValueError(f"values shape {v.shape} does not end with the levels' shape {z.shape}")
    t = np.broadcast_to(np.asarray(target_amsl_m, dtype=np.float64), col_shape)
    lead = v.shape[: v.ndim - z.ndim]
    lax = len(lead)  # the level axis of values
    inside = (t >= z[0]) & (t <= z[-1])
    if n_levels == 1:
        return np.where(inside, np.take(v, 0, axis=lax), np.nan)
    # Index of the level at or below the target, kept so that i + 1 is a level too.
    below = np.sum(z <= t[None], axis=0) - 1
    i = np.clip(below, 0, n_levels - 2)
    z0 = np.take_along_axis(z, i[None], axis=0)[0]
    z1 = np.take_along_axis(z, (i + 1)[None], axis=0)[0]
    frac = (t - z0) / (z1 - z0)
    ib = np.expand_dims(np.broadcast_to(i, lead + col_shape), lax)
    v0 = np.squeeze(np.take_along_axis(v, ib, axis=lax), axis=lax)
    v1 = np.squeeze(np.take_along_axis(v, ib + 1, axis=lax), axis=lax)
    out = v0 + frac * (v1 - v0)
    return np.where(inside, out, np.nan)


def overhead_slice(ds: xr.Dataset, reference: str, height_m: float, tag: int | str = "strongest",
                   reference_tag: int = 0, var: str = "received_power_dbm") -> np.ndarray:
    """One horizontal slice, shape (north, east).

    reference "agl": height_m must be one of the stored levels (above the ground below the drone).
    "tag": height_m above the reference tag (its ground plus its height above ground).
    "amsl": height_m above mean sea level.
    tag: an index into the tag dimension, a tag id, or "strongest" for the largest value over all
    tags at each point.
    """
    if reference not in HEIGHT_REFERENCES:
        raise ValueError(f"reference must be one of {HEIGHT_REFERENCES}, not {reference!r}")
    data = np.asarray(ds[var].values, dtype=np.float64)  # (tag, h, north, east)
    if reference == "agl":
        h = np.asarray(ds["height_agl_m"].values, dtype=np.float64)
        k = np.flatnonzero(np.isclose(h, height_m))
        if k.size == 0:
            raise ValueError(f"{height_m} m above ground is not a stored level; stored: {h.tolist()}")
        per_tag = data[:, k[0]]
    else:
        target = height_m + (tag_amsl_m(ds)[reference_tag] if reference == "tag" else 0.0)
        per_tag = column_interp(level_heights_amsl_m(ds), data, target)
    return _pick_tag(ds, per_tag, tag)


def _pick_tag(ds: xr.Dataset, per_tag: np.ndarray, tag: int | str) -> np.ndarray:
    if tag == "strongest":
        return strongest(per_tag)
    if isinstance(tag, str):
        ids = [str(x) for x in ds["tag_id"].values]
        if tag not in ids:
            raise ValueError(f"no tag {tag!r} in this volume; tags: {ids}")
        tag = ids.index(tag)
    return per_tag[tag]


def strongest(per_tag: np.ndarray) -> np.ndarray:
    """Largest value over axis 0 at each point, ignoring NaN; NaN only where every tag is NaN."""
    a = np.asarray(per_tag, dtype=np.float64)
    finite = np.isfinite(a)
    out = np.where(finite, a, -np.inf).max(axis=0)
    return np.where(finite.any(axis=0), out, np.nan)


def vertical_grid_amsl_m(ground_amsl_m: np.ndarray, heights_agl_m: np.ndarray, n: int = 120) -> np.ndarray:
    """Evenly spaced heights above sea level spanning every column's stored band."""
    g = np.asarray(ground_amsl_m, dtype=np.float64)
    lo = np.nanmin(g) + float(np.min(heights_agl_m))
    hi = np.nanmax(g) + float(np.max(heights_agl_m))
    return np.linspace(lo, hi, n)


def vertical_slice(ds: xr.Dataset, axis: str, index: int, tag: int | str = "strongest",
                   n_z: int = 120, var: str = "received_power_dbm"):
    """A vertical slice along one grid row ("east": height against east at north index `index`)
    or column ("north": height against north at east index `index`).

    Returns (distance_m, z_amsl_m, values (z, distance), ground_amsl_m along the slice).
    """
    data = np.asarray(ds[var].values, dtype=np.float64)
    ground = np.asarray(ds["ground_amsl_m"].values, dtype=np.float64)
    h = np.asarray(ds["height_agl_m"].values, dtype=np.float64)
    if axis == "east":
        dist = np.asarray(ds["east_m"].values, dtype=np.float64)
        col_data, col_ground = data[:, :, index, :], ground[index, :]
    elif axis == "north":
        dist = np.asarray(ds["north_m"].values, dtype=np.float64)
        col_data, col_ground = data[:, :, :, index], ground[:, index]
    else:
        raise ValueError("axis must be 'east' or 'north'")
    z = vertical_grid_amsl_m(col_ground, h, n_z)
    levels = col_ground[None, :] + h[:, None]  # (H, distance)
    out = np.stack([column_interp(levels, col_data, zz) for zz in z], axis=-2)  # (tag, z, distance)
    return dist, z, _pick_tag(ds, out, tag), col_ground


# --- display helpers -------------------------------------------------------------------------------


def hillshade(ground_amsl_m: np.ndarray, east_m: np.ndarray, north_m: np.ndarray,
              azimuth_deg: float = 315.0, altitude_deg: float = 45.0, z_factor: float = 1.0) -> np.ndarray:
    """Shaded relief, 0 (dark) to 1 (lit), on the ground grid (rows north, columns east).

    Slopes by Horn's weighted 3 by 3 differences (B. K. P. Horn, "Hill shading and the reflectance
    map", Proceedings of the IEEE 69(1), 14-47, 1981; written out in the GDAL gdaldem
    documentation, "hillshade", https://gdal.org/programs/gdaldem.html). Brightness is the
    Lambertian term, the cosine of the angle between the surface normal and the direction to the
    light (Horn 1981, section on the reflectance map). Light from the north-west at 45 degrees by
    default, the cartographic convention. NaN ground gives NaN.
    """
    z = np.asarray(ground_amsl_m, dtype=np.float64) * z_factor
    dx = float(np.mean(np.diff(east_m))) if len(east_m) > 1 else 1.0
    dy = float(np.mean(np.diff(north_m))) if len(north_m) > 1 else 1.0
    p = np.pad(z, 1, mode="edge")
    # Horn: dz/dx = ((c + 2f + i) - (a + 2d + g)) / (8 dx), with a..i the 3 by 3 neighbourhood
    # read row by row. Rows here run south to north, so "up" in the kernel is +north.
    a, b, c = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]      # north row
    d, f = p[1:-1, :-2], p[1:-1, 2:]                   # middle row
    g, hh, i = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]  # south row
    dzdx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8.0 * dx)
    dzdy = ((a + 2 * b + c) - (g + 2 * hh + i)) / (8.0 * dy)
    az, alt = np.radians(azimuth_deg), np.radians(altitude_deg)
    light = np.array([np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)])  # east, north, up
    norm = np.sqrt(dzdx**2 + dzdy**2 + 1.0)
    shade = (-dzdx * light[0] - dzdy * light[1] + light[2]) / norm
    return np.clip(shade, 0.0, 1.0)


def power_range_dbm(values) -> tuple[float, float]:
    """Default color range for received power, shared by the page and the figures: the 1st to
    99.5th percentile of the finite values, widened to whole multiples of 5 dB."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (-150.0, -50.0)
    lo = float(np.floor(np.percentile(v, 1.0) / 5.0) * 5.0)
    hi = float(np.ceil(np.percentile(v, 99.5) / 5.0) * 5.0)
    return (lo, hi if hi > lo else lo + 5.0)


def difference_range_db(values) -> float:
    """Half-width of the symmetric color range for a difference: the 99th percentile of |value|,
    rounded up to a whole dB, at least 1 dB."""
    v = np.asarray(values, dtype=np.float64)
    v = np.abs(v[np.isfinite(v)])
    return float(max(1.0, np.ceil(np.percentile(v, 99.0)))) if v.size else 1.0


def check_same_grid(a: xr.Dataset, b: xr.Dataset) -> None:
    """Raise GridMismatchError, saying exactly what differs, unless two volumes share their grid:
    the same east and north positions, stored heights, tags and site reference point. Ground
    heights may differ (comparing two elevation models is one reason to difference volumes)."""
    problems = []
    for name in ("east_m", "north_m", "height_agl_m"):
        va, vb = np.asarray(a[name].values), np.asarray(b[name].values)
        if va.shape != vb.shape:
            problems.append(f"{name} has {va.size} values in the first file and {vb.size} in the second")
        elif not np.allclose(va, vb, rtol=0.0, atol=1e-6):
            problems.append(f"{name} differs (largest difference {np.max(np.abs(va - vb)):.3g} m)")
    ta = [str(x) for x in a["tag_id"].values]
    tb = [str(x) for x in b["tag_id"].values]
    if ta != tb:
        problems.append(f"tags differ: {ta} against {tb}")
    for k in ("reference_lat_deg", "reference_lon_deg"):
        if not np.isclose(float(a.attrs[k]), float(b.attrs[k]), rtol=0.0, atol=1e-9):
            problems.append(f"{k} differs: {a.attrs[k]} against {b.attrs[k]}")
    if problems:
        raise GridMismatchError("the two volumes are not on the same grid, so they cannot be differenced: "
                                + "; ".join(problems))


def is_synthetic(ds: xr.Dataset) -> bool:
    """True for files made by signal_files.synthetic_volume or synthetic_section."""
    return str(ds.attrs.get("synthetic", "")).lower() in ("yes", "true", "1") or ds.attrs.get("code_version") == "synthetic"


# --- positions ---------------------------------------------------------------------------------------


@dataclass
class LatLonToGrid:
    """Maps latitude and longitude to the volume's east and north (meters from the site reference
    point) by a quadratic least-squares fit to the file's own lat_deg and lon_deg grids, so a point
    lands where the computing code put it, whatever projection it used. `max_residual_m` is the
    fit's largest miss at the grid's own points."""

    lat0: float
    lon0: float
    coef_east: np.ndarray
    coef_north: np.ndarray
    max_residual_m: float

    @staticmethod
    def _design(dlat, dlon):
        return np.stack([np.ones_like(dlat), dlat, dlon, dlat * dlat, dlat * dlon, dlon * dlon], axis=-1)

    @classmethod
    def fit(cls, ds: xr.Dataset) -> "LatLonToGrid":
        lat = np.asarray(ds["lat_deg"].values, dtype=np.float64)
        lon = np.asarray(ds["lon_deg"].values, dtype=np.float64)
        E, N = np.meshgrid(np.asarray(ds["east_m"].values, float), np.asarray(ds["north_m"].values, float))
        ok = np.isfinite(lat) & np.isfinite(lon)
        lat0, lon0 = float(np.mean(lat[ok])), float(np.mean(lon[ok]))
        A = cls._design(lat[ok] - lat0, lon[ok] - lon0)
        ce, *_ = np.linalg.lstsq(A, E[ok], rcond=None)
        cn, *_ = np.linalg.lstsq(A, N[ok], rcond=None)
        res = float(np.max(np.hypot(A @ ce - E[ok], A @ cn - N[ok]))) if ok.any() else np.nan
        return cls(lat0, lon0, ce, cn, res)

    def __call__(self, lat_deg, lon_deg) -> tuple[np.ndarray, np.ndarray]:
        A = self._design(np.asarray(lat_deg, float) - self.lat0, np.asarray(lon_deg, float) - self.lon0)
        return A @ self.coef_east, A @ self.coef_north


# --- measured pulses ----------------------------------------------------------------------------------


@dataclass
class Pulses:
    """Measured pulses in the layout of validation/cumbria/pulses.csv (task w1-5)."""

    lat_deg: np.ndarray
    lon_deg: np.ndarray
    amsl_m: np.ndarray
    snr_db: np.ndarray
    signal_dbm_per_hz: np.ndarray
    flight_id: list[str]
    tag_name: list[str]
    utc_time: list[str]
    source: str = ""
    notes: list[str] = field(default_factory=list)


def _float(row: dict, key: str) -> float:
    try:
        return float(row.get(key, "") or "nan")
    except ValueError:
        return float("nan")


def read_pulses(path: str | Path) -> Pulses:
    """Read a pulse CSV with the columns task w1-5 defines (validation/cumbria/README.md, "Columns").

    Needs drone_lat_deg and drone_lon_deg. Uses, when present: flight_id, tag_name, utc_time,
    drone_amsl_m, snr_db, noise_dbm_per_hz. The measured signal is the detector's signal density,
    snr_db + noise_dbm_per_hz, in dBm/Hz at the receiver input (the same README, "Noise and signal
    level"). Rows without a finite position are dropped.
    """
    path = Path(path)
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path}: no rows")
    for col in ("drone_lat_deg", "drone_lon_deg"):
        if col not in rows[0]:
            raise ValueError(f"{path}: no {col} column; expected the layout of validation/cumbria/pulses.csv")
    notes = []
    if "noise_dbm_per_hz" not in rows[0]:
        notes.append("no noise_dbm_per_hz column, so no signal density; pulses can be colored by SNR only")
    lat = np.array([_float(r, "drone_lat_deg") for r in rows])
    lon = np.array([_float(r, "drone_lon_deg") for r in rows])
    keep = np.isfinite(lat) & np.isfinite(lon)
    rows = [r for r, k in zip(rows, keep) if k]
    snr = np.array([_float(r, "snr_db") for r in rows])
    noise = np.array([_float(r, "noise_dbm_per_hz") for r in rows])
    snr = np.where(np.isfinite(snr), snr, np.nan)  # -inf SNR (unconfirmed rows) carries no level
    return Pulses(
        lat_deg=lat[keep], lon_deg=lon[keep],
        amsl_m=np.array([_float(r, "drone_amsl_m") for r in rows]),
        snr_db=snr, signal_dbm_per_hz=snr + noise,
        flight_id=[r.get("flight_id", "") or "" for r in rows],
        tag_name=[r.get("tag_name", "") or str(r.get("tag_id", "")) for r in rows],
        utc_time=[r.get("utc_time", "") or "" for r in rows],
        source=str(path), notes=notes,
    )
