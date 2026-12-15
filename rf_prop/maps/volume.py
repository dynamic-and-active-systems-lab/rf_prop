"""Signal volumes and cross-sections: the link model evaluated on a grid or along a line.

Every value is one call to models.link.Link.received_power with the drone level and heading
north. Nothing here changes the physics; it only chooses where to evaluate and stores the result
in the layout of io/signal_files.py (docs/INTERFACES.md section 7).

Heights: a volume is computed on levels of constant drone-antenna height above the ground below
the drone (height_agl_m, terrain following). The drone's own height above sea level is that
ground, plus height_agl_m, plus the antenna's drop below the drone (the scenario's
receiver.antenna.height_below_platform_m), because link.received_power takes the drone's position
and subtracts the drop itself.

Grid: east and north positions from the site's reference point, in its local east-north-up frame
(models.geometry), at whole multiples of the spacing, so every volume of a site lines up. Each tag
is computed over its own square, extent_m on a side and centered on the tag; a grid point outside
a tag's square is NaN for that tag. One grid serves all tags, so tags far apart make a large grid
that is mostly NaN for each of them.

A point the link model cannot evaluate raises ValueError there (no elevation data under the drone,
the tag or the path between them); it is stored as NaN and counted, and the run goes on.

Words: this module and the file format (io/signal_files.py, schema version 1) still say "tag" for
the transmitter and "drone" for the receiving platform, as uavrt_sim did. The Python interface
takes TransmitterSpec and ScenarioSpec.transmitters; the file format's names change only with a
new schema version.
"""

from __future__ import annotations

import logging
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass

import numpy as np
import xarray as xr
from pyproj import Geod

from ..io import signal_files
from .. import geometry
from ..link import Link
from ..scenario import ScenarioSpec, TransmitterSpec
from ..types import GeoPoint
from . import provenance

log = logging.getLogger(__name__)

DEFAULT_HEIGHTS_AGL_M = (10.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0)
DEFAULT_SPACING_M = 25.0
DEFAULT_EXTENT_M = 2000.0
DEFAULT_SECTION_SPACING_M = 5.0
SECTION_MAX_SPACING_M = 5.0  # task brief: a section's spacing is never coarser than this

# Optional per-point components (io/signal_files.py), and the LinkResult field each comes from.
COMPONENTS = {
    "near_loss_db": ("near_loss_db", "dB", "near-model (two-ray) link loss, including the drone antenna's gain"),
    "far_loss_db": ("far_loss_db", "dB", "far-model (ITU-R P.1812) link loss, including the drone antenna's "
                    "gain toward the tag; NaN where the far model was not evaluated"),
    "blend_weight": ("blend_weight", "1", "weight of the far model in the blend, 0 to 1"),
    "rx_gain_direct_dbi": ("rx_gain_direct_dbi", "dBi", "drone antenna gain along the straight line to the tag"),
}

# Messages kept per run for the file's attributes, so a NaN region can be explained.
_MAX_MESSAGES = 5

_GEOD = Geod(ellps="WGS84")


# --- elevation lookups that tolerate missing coverage ------------------------------------------


def ground_lookup(dem, lat_deg, lon_deg) -> tuple[np.ndarray, np.ndarray]:
    """(ground height above sea level in meters, index of the source used) for each point.

    NaN and -1 where no chosen source covers a point. terrain.Dem raises ValueError for any
    uncovered point in a batch, so on that error the batch is looked up one point at a time.
    """
    lat = np.asarray(lat_deg, dtype=np.float64)
    lon = np.asarray(lon_deg, dtype=np.float64)
    lat, lon = np.broadcast_arrays(lat, lon)
    names = dem.source_names
    try:
        h = np.asarray(dem.elevation_amsl_m(lat, lon), dtype=np.float64).reshape(lat.shape)
        idx = np.array([names.index(n) for n in dem.source_name(lat, lon)], dtype=np.int8).reshape(lat.shape)
        return h, idx
    except ValueError:
        pass
    h = np.full(lat.shape, np.nan)
    idx = np.full(lat.shape, -1, dtype=np.int8)
    for k in np.ndindex(lat.shape):
        try:
            h[k] = float(dem.elevation_amsl_m(lat[k], lon[k]))
            idx[k] = names.index(dem.source_name(lat[k], lon[k])[0])
        except ValueError:
            continue
    return h, idx


# --- the per-point work, shared by volumes and sections ------------------------------------------


@dataclass
class _Batch:
    """Points to evaluate: positions, ground, and which tags to compute at each."""

    lat_deg: np.ndarray  # (n,)
    lon_deg: np.ndarray  # (n,)
    ground_amsl_m: np.ndarray  # (n,)
    wanted: np.ndarray  # (n_tag, n) bool


def _evaluate(lk: Link, tags: tuple[TransmitterSpec, ...], batch: _Batch, heights_agl_m: np.ndarray,
              components: bool) -> tuple[dict[str, np.ndarray], int, list[str]]:
    """Received power (and components) of shape (n_tag, n_height, n) for one batch of points."""
    n = batch.lat_deg.size
    shape = (len(tags), heights_agl_m.size, n)
    names = ["received_power_dbm"] + (list(COMPONENTS) if components else [])
    out = {k: np.full(shape, np.nan) for k in names}
    drop_m = lk.scenario.receiver.antenna.height_below_platform_m
    failed = 0
    messages: list[str] = []
    for j in range(n):
        g = batch.ground_amsl_m[j]
        for t, tag in enumerate(tags):
            if not batch.wanted[t, j]:
                continue
            if not np.isfinite(g):
                failed += heights_agl_m.size
                continue
            for k, h in enumerate(heights_agl_m):
                drone = GeoPoint(float(batch.lat_deg[j]), float(batch.lon_deg[j]), float(g + h + drop_m))
                try:
                    r = lk.received_power(tag, drone, provenance.LEVEL_NORTH)
                except ValueError as e:
                    failed += 1
                    msg = f"tag {tag.id}: {e}"
                    if len(messages) < _MAX_MESSAGES and msg not in messages:
                        messages.append(msg)
                    continue
                out["received_power_dbm"][t, k, j] = r.received_power_dbm
                if components:
                    for name, (field, _, _) in COMPONENTS.items():
                        out[name][t, k, j] = getattr(r, field)
    return out, failed, messages


# Worker processes each open the elevation data once, in the initializer.
_WORKER: dict = {}


def _init_worker(scenario: ScenarioSpec) -> None:
    logging.basicConfig(level=logging.WARNING)
    _WORKER["link"] = Link(scenario)


def _worker_row(i: int, batch: _Batch, heights_agl_m: np.ndarray, components: bool):
    lk = _WORKER["link"]
    return (i, *_evaluate(lk, lk.scenario.transmitters, batch, heights_agl_m, components))


def default_workers() -> int:
    """Processes to use when not told: every core but two, at least one."""
    return max(1, (os.cpu_count() or 1) - 2)


# --- volumes -----------------------------------------------------------------------------------


def check_heights(heights_agl_m) -> np.ndarray:
    h = np.unique(np.asarray(heights_agl_m, dtype=np.float64).ravel())
    if h.size == 0:
        raise ValueError("heights_agl_m: give at least one height")
    if not np.all(np.isfinite(h)) or np.any(h <= 0):
        raise ValueError(f"heights_agl_m: every height must be above 0 m, got {list(heights_agl_m)}")
    return h


@dataclass
class VolumeGrid:
    east_m: np.ndarray  # (n_east,)
    north_m: np.ndarray  # (n_north,)
    lat_deg: np.ndarray  # (n_north, n_east)
    lon_deg: np.ndarray  # (n_north, n_east)
    tag_east_m: np.ndarray  # (n_tag,)
    tag_north_m: np.ndarray  # (n_tag,)
    in_square: np.ndarray  # (n_tag, n_north, n_east) bool: inside that tag's square


def volume_grid(scenario: ScenarioSpec, spacing_m: float = DEFAULT_SPACING_M,
                extent_m: float = DEFAULT_EXTENT_M) -> VolumeGrid:
    """The grid covering every tag's square, at multiples of spacing_m from the reference point."""
    if not (math.isfinite(spacing_m) and spacing_m > 0):
        raise ValueError(f"spacing_m must be positive, got {spacing_m}")
    if not (math.isfinite(extent_m) and extent_m >= spacing_m):
        raise ValueError(f"extent_m must be at least spacing_m ({spacing_m} m), got {extent_m}")
    ref = scenario.site.reference
    origin = GeoPoint(ref.lat_deg, ref.lon_deg, 0.0)
    lat_t = [t.position.lat_deg for t in scenario.transmitters]
    lon_t = [t.position.lon_deg for t in scenario.transmitters]
    te, tn, _ = geometry.geodetic_to_enu(lat_t, lon_t, 0.0, origin)
    half = extent_m / 2.0
    eps = 1e-9 * extent_m

    def axis(centres):
        lo = math.ceil((float(np.min(centres)) - half - eps) / spacing_m)
        hi = math.floor((float(np.max(centres)) + half + eps) / spacing_m)
        return np.arange(lo, hi + 1, dtype=np.float64) * spacing_m

    east = axis(te)
    north = axis(tn)
    E, N = np.meshgrid(east, north)
    lat, lon, _ = geometry.enu_to_geodetic(E, N, 0.0, origin)
    in_square = (np.abs(E[None] - te[:, None, None]) <= half + eps) & (np.abs(N[None] - tn[:, None, None]) <= half + eps)
    return VolumeGrid(east, north, lat, lon, np.asarray(te), np.asarray(tn), in_square)


def compute_volume(
    scenario: ScenarioSpec,
    spacing_m: float = DEFAULT_SPACING_M,
    heights_agl_m=DEFAULT_HEIGHTS_AGL_M,
    extent_m: float = DEFAULT_EXTENT_M,
    components: bool = False,
    workers: int = 1,
    link_model: Link | None = None,
) -> xr.Dataset:
    """A signal volume (docs/INTERFACES.md section 7) for every tag of the scenario.

    workers > 1 evaluates rows of the grid in that many processes (concurrent.futures), each
    opening the elevation data once. workers = 1 runs here, with link_model if given.
    """
    created = provenance.utc_now()
    heights = check_heights(heights_agl_m)
    lk = link_model if link_model is not None else Link(scenario)
    grid = volume_grid(scenario, spacing_m, extent_m)
    tags = scenario.transmitters
    ground, src_idx = ground_lookup(lk.dem, grid.lat_deg, grid.lon_deg)
    tag_ground, _ = ground_lookup(lk.dem, [t.position.lat_deg for t in tags], [t.position.lon_deg for t in tags])

    n_north, n_east = ground.shape
    names = ["received_power_dbm"] + (list(COMPONENTS) if components else [])
    data = {k: np.full((len(tags), heights.size, n_north, n_east), np.nan) for k in names}
    failed = 0
    messages: list[str] = []
    batches = [
        _Batch(grid.lat_deg[i], grid.lon_deg[i], ground[i], grid.in_square[:, i, :]) for i in range(n_north)
    ]
    n_points = int(grid.in_square.sum()) * heights.size
    log.info("volume %s: %d x %d grid at %g m, %d heights, %d tags, %d link evaluations, %d process(es)",
             scenario.name, n_east, n_north, spacing_m, heights.size, len(tags), n_points, workers)

    def store(i, out, nf, msgs):
        nonlocal failed
        for k in names:
            data[k][:, :, i, :] = out[k]
        failed += nf
        for m in msgs:
            if len(messages) < _MAX_MESSAGES and m not in messages:
                messages.append(m)

    if workers <= 1:
        for i, b in enumerate(batches):
            store(i, *_evaluate(lk, tags, b, heights, components))
            _progress(i + 1, n_north)
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_worker,
                                 initargs=(scenario,)) as pool:
            futures = [pool.submit(_worker_row, i, b, heights, components) for i, b in enumerate(batches)]
            for done, f in enumerate(as_completed(futures), start=1):
                store(*f.result())
                _progress(done, n_north)
    if failed:
        log.warning("volume %s: %d of %d points could not be evaluated and are NaN; first reasons: %s",
                    scenario.name, failed, n_points, messages)

    used = lk.dem.source_names
    attrs = provenance.common_attrs(scenario, signal_files.VOLUME_SCHEMA, used, created)
    attrs.update({
        "grid_spacing_m": float(spacing_m),
        "extent_m": float(extent_m),
        "extent_note": "each tag is computed over a square extent_m on a side centered on it; NaN outside",
        "link_evaluations": n_points,
        "points_not_evaluated": int(failed),
        "points_not_evaluated_reasons": "\n".join(messages) if messages else "none",
    })
    ref = scenario.site.reference
    tag_vars = {
        "tag_lat_deg": (("tag",), np.array([t.position.lat_deg for t in tags]), {"units": "degrees_north"}),
        "tag_lon_deg": (("tag",), np.array([t.position.lon_deg for t in tags]), {"units": "degrees_east"}),
        "tag_east_m": (("tag",), grid.tag_east_m, {"units": "m", "long_name": "tag east of the site reference point"}),
        "tag_north_m": (("tag",), grid.tag_north_m, {"units": "m", "long_name": "tag north of the site reference point"}),
        "tag_height_agl_m": (("tag",), np.array([t.height_agl_m for t in tags]), {"units": "m"}),
        "tag_ground_amsl_m": (("tag",), tag_ground, {"units": "m", "long_name": "ground height at the tag (EGM2008)"}),
        "tag_frequency_hz": (("tag",), np.array([t.frequency_hz for t in tags]), {"units": "Hz"}),
        "tag_eirp_dbm": (("tag",), np.array([t.eirp_dbm for t in tags]), {"units": "dBm"}),
    }
    dims4 = ("tag", "height_agl", "north", "east")
    data_vars = {
        "received_power_dbm": (dims4, data["received_power_dbm"], {
            "units": "dBm", "long_name": "median received power at the receiver input", "grid_mapping": "crs"}),
        "ground_amsl_m": (("north", "east"), ground, {
            "units": "m", "long_name": "ground height above mean sea level (EGM2008)", "grid_mapping": "crs"}),
        "elevation_source_index": (("north", "east"), src_idx, _source_index_attrs(used)),
        "crs": ((), np.int32(0), _grid_mapping_attrs(ref.lat_deg, ref.lon_deg)),
        **tag_vars,
    }
    for name in COMPONENTS if components else ():
        _, units, long_name = COMPONENTS[name]
        data_vars[name] = (dims4, data[name], {"units": units, "long_name": long_name, "grid_mapping": "crs"})
    ds = xr.Dataset(
        data_vars=data_vars,
        coords={
            "tag_id": (("tag",), np.array([t.id for t in tags])),
            "height_agl_m": (("height_agl",), heights, {
                "units": "m", "long_name": "drone antenna height above the ground below it", "positive": "up"}),
            "north_m": (("north",), grid.north_m, {
                "units": "m", "long_name": "north of the site reference point", "standard_name": "projection_y_coordinate"}),
            "east_m": (("east",), grid.east_m, {
                "units": "m", "long_name": "east of the site reference point", "standard_name": "projection_x_coordinate"}),
            "lat_deg": (("north", "east"), grid.lat_deg, {"units": "degrees_north", "standard_name": "latitude"}),
            "lon_deg": (("north", "east"), grid.lon_deg, {"units": "degrees_east", "standard_name": "longitude"}),
        },
        attrs=attrs,
    )
    signal_files.validate_volume(ds)
    return ds


def _progress(done: int, total: int) -> None:
    step = max(1, total // 10)
    if done == total or done % step == 0:
        log.info("  %d of %d rows done", done, total)


def _source_index_attrs(used: list[str]) -> dict:
    return {
        "long_name": "index into the elevation_sources attribute (comma-separated, 0 first); -1 where no source covers",
        "flag_values": np.arange(-1, len(used), dtype=np.int8),
        "flag_meanings": " ".join(["none"] + used),
    }


def orthographic_proj4(lat0_deg: float, lon0_deg: float) -> str:
    """The map projection whose x and y equal east_m and north_m of the local ENU frame.

    The ENU frame's horizontal plane is tangent to the WGS84 ellipsoid at the reference point; the
    ellipsoidal orthographic projection (PROJ "ortho", EPSG method 9840, Orthographic) maps points
    onto that plane. Checked numerically against models.geometry: 0.7 mm apart at 3 km.
    """
    return f"+proj=ortho +lat_0={lat0_deg!r} +lon_0={lon0_deg!r} +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs"


def _grid_mapping_attrs(lat0_deg: float, lon0_deg: float) -> dict:
    # CF-1.8 Appendix F, "Orthographic".
    from pyproj import CRS

    return {
        "grid_mapping_name": "orthographic",
        "latitude_of_projection_origin": float(lat0_deg),
        "longitude_of_projection_origin": float(lon0_deg),
        "false_easting": 0.0,
        "false_northing": 0.0,
        "semi_major_axis": 6378137.0,
        "inverse_flattening": 298.257223563,
        "crs_wkt": CRS.from_proj4(orthographic_proj4(lat0_deg, lon0_deg)).to_wkt(),
        "proj4": orthographic_proj4(lat0_deg, lon0_deg),
    }


# --- sections ----------------------------------------------------------------------------------


def section_line(tag: TransmitterSpec, to_lat_lon: tuple[float, float] | None = None, azimuth_deg: float | None = None,
                 length_m: float | None = None, spacing_m: float = DEFAULT_SECTION_SPACING_M):
    """Points along the geodesic from the tag: (along_m, lat_deg, lon_deg, end_lat_deg, end_lon_deg).

    Give either to_lat_lon or both azimuth_deg (clockwise from true north) and length_m. The line is
    cut into ceil(length / spacing_m) equal steps, as terrain.terrain_profile does, so no step is
    longer than spacing_m.
    """
    if not (math.isfinite(spacing_m) and 0 < spacing_m <= SECTION_MAX_SPACING_M):
        raise ValueError(f"spacing_m must be above 0 and at most {SECTION_MAX_SPACING_M} m, got {spacing_m}")
    lat0, lon0 = tag.position.lat_deg, tag.position.lon_deg
    if to_lat_lon is not None:
        if azimuth_deg is not None or length_m is not None:
            raise ValueError("give either to_lat_lon or azimuth_deg with length_m, not both")
        end_lat, end_lon = (float(v) for v in to_lat_lon)
        az, _, length = _GEOD.inv(lon0, lat0, end_lon, end_lat)
    else:
        if azimuth_deg is None or length_m is None:
            raise ValueError("give either to_lat_lon or both azimuth_deg and length_m")
        az, length = float(azimuth_deg), float(length_m)
        end_lon, end_lat, _ = _GEOD.fwd(lon0, lat0, az, length)
    if not (math.isfinite(length) and length > 0):
        raise ValueError(f"the line must have a positive length, got {length} m")
    n_steps = max(1, math.ceil(length / spacing_m - 1e-9))
    along = length * np.arange(n_steps + 1, dtype=np.float64) / n_steps
    # Karney's geodesic (pyproj Geod), direct problem, as in terrain.terrain_profile.
    lon, lat, _ = _GEOD.fwd(np.full(along.size, lon0), np.full(along.size, lat0), np.full(along.size, az), along)
    lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    lat[0], lon[0] = lat0, lon0
    lat[-1], lon[-1] = end_lat, end_lon
    along[-1] = length
    return along, lat, lon, float(end_lat), float(end_lon)


def compute_section(
    scenario: ScenarioSpec,
    tag_id: str,
    to_lat_lon: tuple[float, float] | None = None,
    azimuth_deg: float | None = None,
    length_m: float | None = None,
    spacing_m: float = DEFAULT_SECTION_SPACING_M,
    heights_agl_m=DEFAULT_HEIGHTS_AGL_M,
    components: bool = False,
    link_model: Link | None = None,
) -> xr.Dataset:
    """A signal section (docs/INTERFACES.md section 7) along a line starting at one tag."""
    created = provenance.utc_now()
    tags = {t.id: t for t in scenario.transmitters}
    if tag_id not in tags:
        raise ValueError(f"tag_id: {tag_id!r} is not in scenario {scenario.name!r}; it has {list(tags)}")
    tag = tags[tag_id]
    heights = check_heights(heights_agl_m)
    lk = link_model if link_model is not None else Link(scenario)
    along, lat, lon, end_lat, end_lon = section_line(tag, to_lat_lon, azimuth_deg, length_m, spacing_m)
    ground, src_idx = ground_lookup(lk.dem, lat, lon)
    used = lk.dem.source_names
    # Clutter as the far model sees it: the site's clutter, set to 0 on points whose height comes from
    # a surface model (docs/INTERFACES.md section 6, rule 3), NaN where there is no elevation data.
    surface = {s.name for s in scenario.site.elevation_sources if s.surface == "surface"}
    site_clutter_m = scenario.site.clutter.height_m if scenario.site.clutter is not None else 0.0
    clutter = np.array([np.nan if i < 0 else (0.0 if used[i] in surface else site_clutter_m) for i in src_idx])

    batch = _Batch(lat, lon, ground, np.ones((1, along.size), dtype=bool))
    out, failed, messages = _evaluate(lk, (tag,), batch, heights, components)
    if failed:
        log.warning("section: %d points could not be evaluated and are NaN; first reasons: %s", failed, messages)

    attrs = provenance.common_attrs(scenario, signal_files.SECTION_SCHEMA, used, created)
    attrs.update({
        "tag_id": tag.id,
        "start_lat_deg": float(lat[0]),
        "start_lon_deg": float(lon[0]),
        "end_lat_deg": end_lat,
        "end_lon_deg": end_lon,
        "azimuth_deg": float(_GEOD.inv(lon[0], lat[0], end_lon, end_lat)[0] % 360.0),
        "length_m": float(along[-1]),
        "spacing_m": float(along[1] - along[0]) if along.size > 1 else 0.0,
        "tag_height_agl_m": float(tag.height_agl_m),
        "tag_frequency_hz": float(tag.frequency_hz),
        "tag_eirp_dbm": float(tag.eirp_dbm),
        "points_not_evaluated": int(failed),
        "points_not_evaluated_reasons": "\n".join(messages) if messages else "none",
    })
    dims2 = ("height_agl", "along")
    data_vars = {
        "received_power_dbm": (dims2, out["received_power_dbm"][0], {
            "units": "dBm", "long_name": "median received power at the receiver input"}),
        "ground_amsl_m": (("along",), ground, {"units": "m", "long_name": "ground height above mean sea level (EGM2008)"}),
        "clutter_height_m": (("along",), clutter, {
            "units": "m", "long_name": "clutter height above ground as the far model sees it (0 on surface-model points)"}),
        "elevation_source_index": (("along",), src_idx, _source_index_attrs(used)),
    }
    for name in COMPONENTS if components else ():
        _, units, long_name = COMPONENTS[name]
        data_vars[name] = (dims2, out[name][0], {"units": units, "long_name": long_name})
    ds = xr.Dataset(
        data_vars=data_vars,
        coords={
            "along_m": (("along",), along, {"units": "m", "long_name": "distance from the tag along the line"}),
            "height_agl_m": (("height_agl",), heights, {
                "units": "m", "long_name": "drone antenna height above the ground below it", "positive": "up"}),
            "lat_deg": (("along",), lat, {"units": "degrees_north", "standard_name": "latitude"}),
            "lon_deg": (("along",), lon, {"units": "degrees_east", "standard_name": "longitude"}),
        },
        attrs=attrs,
    )
    signal_files.validate_section(ds)
    return ds
