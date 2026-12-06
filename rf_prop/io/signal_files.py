"""The signal volume and signal section files. Owned by the coordinator.

These are the hand-off between computing (task w2-1, uavrt_sim/maps) and viewing (task w2-3,
uavrt_sim/viz), so both can be built at once. The layout is in docs/INTERFACES.md section 7,
"Signal volume and section files"; validate_volume and validate_section enforce it, and
synthetic_volume and synthetic_section make files with made-up values for building and testing a
viewer before real ones exist.

Files are NetCDF-4 following the CF-1.8 conventions, written with xarray and the h5netcdf engine.
ParaView, QGIS and Panoply open them directly.

Heights: the volume is computed on levels of constant height above the ground below the drone
(terrain following, how a survey is flown). ground_amsl_m is stored, so other references (above
the tag, above sea level) are derived by interpolating each column within the computed band.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

VOLUME_SCHEMA = "signal_volume/1"
SECTION_SCHEMA = "signal_section/1"
ENGINE = "h5netcdf"

_VOLUME_REQUIRED_VARS = {
    "received_power_dbm": ("tag", "height_agl", "north", "east"),
    "ground_amsl_m": ("north", "east"),
    "elevation_source_index": ("north", "east"),
    "tag_lat_deg": ("tag",),
    "tag_lon_deg": ("tag",),
    "tag_east_m": ("tag",),
    "tag_north_m": ("tag",),
    "tag_height_agl_m": ("tag",),
    "tag_ground_amsl_m": ("tag",),
}
_VOLUME_OPTIONAL_VARS = {
    "near_loss_db": ("tag", "height_agl", "north", "east"),
    "far_loss_db": ("tag", "height_agl", "north", "east"),
    "blend_weight": ("tag", "height_agl", "north", "east"),
    "rx_gain_direct_dbi": ("tag", "height_agl", "north", "east"),
}
_VOLUME_COORDS = {
    "tag_id": ("tag",),
    "height_agl_m": ("height_agl",),
    "north_m": ("north",),
    "east_m": ("east",),
    "lat_deg": ("north", "east"),
    "lon_deg": ("north", "east"),
}
_SECTION_REQUIRED_VARS = {
    "received_power_dbm": ("height_agl", "along"),
    "ground_amsl_m": ("along",),
    "clutter_height_m": ("along",),
    "elevation_source_index": ("along",),
}
_SECTION_OPTIONAL_VARS = {
    "near_loss_db": ("height_agl", "along"),
    "far_loss_db": ("height_agl", "along"),
    "blend_weight": ("height_agl", "along"),
    "rx_gain_direct_dbi": ("height_agl", "along"),
}
_SECTION_COORDS = {
    "along_m": ("along",),
    "height_agl_m": ("height_agl",),
    "lat_deg": ("along",),
    "lon_deg": ("along",),
}
_COMMON_ATTRS = (
    "Conventions",
    "uavrt_sim_schema",
    "scenario_yaml",
    "site_yaml",
    "code_version",
    "created_utc",
    "elevation_order",
    "elevation_sources",
    "noise_floor_dbm_per_hz",
    "reference_lat_deg",
    "reference_lon_deg",
)


class SignalFileError(ValueError):
    """A signal volume or section does not follow docs/INTERFACES.md section 7."""


def _check(ds: xr.Dataset, schema: str, coords: dict, required: dict, optional: dict) -> None:
    problems = []
    if ds.attrs.get("uavrt_sim_schema") != schema:
        problems.append(f"attribute uavrt_sim_schema is {ds.attrs.get('uavrt_sim_schema')!r}, expected {schema!r}")
    for a in _COMMON_ATTRS:
        if a not in ds.attrs:
            problems.append(f"missing attribute {a}")
    for group, must in ((coords, True), (required, True), (optional, False)):
        for name, dims in group.items():
            if name not in ds.variables:
                if must:
                    problems.append(f"missing {name}")
                continue
            if tuple(ds[name].dims) != dims:
                problems.append(f"{name} has dims {tuple(ds[name].dims)}, expected {dims}")
            if name not in ("tag_id", "elevation_source_index") and "units" not in ds[name].attrs:
                problems.append(f"{name} has no units attribute")
    for c in ("north_m", "east_m", "height_agl_m", "along_m"):
        if c in ds.variables and ds[c].size > 1 and not np.all(np.diff(ds[c].values) > 0):
            problems.append(f"{c} must be strictly increasing")
    if problems:
        raise SignalFileError("; ".join(problems))


def validate_volume(ds: xr.Dataset) -> None:
    """Raise SignalFileError listing every way ds departs from the signal volume layout."""
    _check(ds, VOLUME_SCHEMA, _VOLUME_COORDS, _VOLUME_REQUIRED_VARS, _VOLUME_OPTIONAL_VARS)


def validate_section(ds: xr.Dataset) -> None:
    """Raise SignalFileError listing every way ds departs from the signal section layout."""
    _check(ds, SECTION_SCHEMA, _SECTION_COORDS, _SECTION_REQUIRED_VARS, _SECTION_OPTIONAL_VARS)
    for a in ("tag_id", "start_lat_deg", "start_lon_deg", "end_lat_deg", "end_lon_deg"):
        if a not in ds.attrs:
            raise SignalFileError(f"missing attribute {a}")


def write(ds: xr.Dataset, path: str | Path) -> Path:
    """Validate, then write a volume or section file. Returns the path."""
    schema = ds.attrs.get("uavrt_sim_schema")
    (validate_volume if schema == VOLUME_SCHEMA else validate_section)(ds)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path, engine=ENGINE)
    return path


def read(path: str | Path) -> xr.Dataset:
    """Open and validate a volume or section file."""
    ds = xr.load_dataset(Path(path), engine=ENGINE)
    schema = ds.attrs.get("uavrt_sim_schema")
    if schema == VOLUME_SCHEMA:
        validate_volume(ds)
    elif schema == SECTION_SCHEMA:
        validate_section(ds)
    else:
        raise SignalFileError(f"{path}: not a uavrt_sim signal file (uavrt_sim_schema={schema!r})")
    return ds


# --- made-up files for building viewers --------------------------------------------------------


def _attrs(schema: str) -> dict:
    return {
        "Conventions": "CF-1.8",
        "uavrt_sim_schema": schema,
        "scenario_yaml": "# synthetic: made-up values for testing viewers, not a simulation\n",
        "site_yaml": "# synthetic\n",
        "code_version": "synthetic",
        "created_utc": "1970-01-01T00:00:00Z",
        "elevation_order": "synthetic",
        "elevation_sources": "synthetic",
        "noise_floor_dbm_per_hz": -160.0,
        "reference_lat_deg": 54.43,
        "reference_lon_deg": -2.96,
        "synthetic": "yes",
    }


def _ground(east_m, north_m, grid: bool = False):
    # A 120 m hill 1 km north-east of the reference, on a gentle slope.
    e, n = np.meshgrid(east_m, north_m) if grid else (np.asarray(east_m), np.asarray(north_m))
    return 100.0 + 0.01 * e + 120.0 * np.exp(-(((e - 1000.0) ** 2 + (n - 1000.0) ** 2) / (2 * 400.0**2)))


def _fake_power(dist_m, height_m, f_hz=173.3e6, eirp_dbm=-20.0):
    lam = 2.998e8 / f_hz
    r = np.hypot(dist_m, height_m) + 1.0
    return eirp_dbm - 20 * np.log10(4 * np.pi * r / lam) - 10.0 * np.exp(-height_m / 40.0) - 1e-3 * dist_m


def synthetic_volume(n_east: int = 81, n_north: int = 81, spacing_m: float = 50.0, heights_m=(10, 20, 40, 60, 90, 120)) -> xr.Dataset:
    """A volume with made-up but plausible-looking values: two tags, a hill, NaN in one corner."""
    east = (np.arange(n_east) - n_east // 2) * spacing_m
    north = (np.arange(n_north) - n_north // 2) * spacing_m
    h = np.asarray(heights_m, dtype=float)
    ground = _ground(east, north, grid=True)
    tags_en = np.array([[0.0, 0.0], [600.0, -400.0]])
    p = np.empty((len(tags_en), h.size, north.size, east.size), dtype=np.float32)
    E, N = np.meshgrid(east, north)
    for i, (te, tn) in enumerate(tags_en):
        d = np.hypot(E - te, N - tn)
        p[i] = _fake_power(d[None], h[:, None, None])
    p[:, :, -5:, -5:] = np.nan  # outside elevation coverage, as real files can be
    lat0, lon0 = 54.43, -2.96
    lat = lat0 + N / 111_320.0
    lon = lon0 + E / (111_320.0 * np.cos(np.radians(lat0)))
    t_lat = lat0 + tags_en[:, 1] / 111_320.0
    t_lon = lon0 + tags_en[:, 0] / (111_320.0 * np.cos(np.radians(lat0)))
    ds = xr.Dataset(
        data_vars={
            "received_power_dbm": (("tag", "height_agl", "north", "east"), p, {"units": "dBm", "long_name": "median received power at the receiver input"}),
            "ground_amsl_m": (("north", "east"), ground.astype(np.float32), {"units": "m", "long_name": "ground height above mean sea level (EGM2008)"}),
            "elevation_source_index": (("north", "east"), np.zeros(ground.shape, dtype=np.int8), {"long_name": "index into the elevation_sources attribute"}),
            "tag_lat_deg": (("tag",), t_lat, {"units": "degrees_north"}),
            "tag_lon_deg": (("tag",), t_lon, {"units": "degrees_east"}),
            "tag_east_m": (("tag",), tags_en[:, 0], {"units": "m"}),
            "tag_north_m": (("tag",), tags_en[:, 1], {"units": "m"}),
            "tag_height_agl_m": (("tag",), np.array([0.05, 0.05]), {"units": "m"}),
            "tag_ground_amsl_m": (("tag",), _ground(tags_en[:, 0], tags_en[:, 1]), {"units": "m"}),
        },
        coords={
            "tag_id": (("tag",), np.array(["tag-a", "tag-b"])),
            "height_agl_m": (("height_agl",), h, {"units": "m", "long_name": "drone antenna height above the ground below it"}),
            "north_m": (("north",), north, {"units": "m", "long_name": "north of the site reference point"}),
            "east_m": (("east",), east, {"units": "m", "long_name": "east of the site reference point"}),
            "lat_deg": (("north", "east"), lat, {"units": "degrees_north"}),
            "lon_deg": (("north", "east"), lon, {"units": "degrees_east"}),
        },
        attrs=_attrs(VOLUME_SCHEMA),
    )
    validate_volume(ds)
    return ds


def synthetic_section(n_along: int = 201, length_m: float = 2000.0, heights_m=(10, 20, 40, 60, 90, 120)) -> xr.Dataset:
    """A cross-section with made-up values, from a tag out to length_m, with its components."""
    along = np.linspace(0.0, length_m, n_along)
    h = np.asarray(heights_m, dtype=float)
    p = _fake_power(along[None], h[:, None]).astype(np.float32)
    w = np.clip((along - 250.0) / 250.0, 0, 1)
    w = (w * w * (3 - 2 * w))[None].repeat(h.size, 0)
    lat0, lon0 = 54.43, -2.96
    ds = xr.Dataset(
        data_vars={
            "received_power_dbm": (("height_agl", "along"), p, {"units": "dBm"}),
            "near_loss_db": (("height_agl", "along"), (-20.0 - p + 1.0).astype(np.float32), {"units": "dB"}),
            "far_loss_db": (("height_agl", "along"), (-20.0 - p - 1.0).astype(np.float32), {"units": "dB"}),
            "blend_weight": (("height_agl", "along"), w.astype(np.float32), {"units": "1"}),
            "ground_amsl_m": (("along",), _ground(along, np.zeros_like(along)).astype(np.float32), {"units": "m"}),
            "clutter_height_m": (("along",), np.where((along > 600) & (along < 1100), 15.0, 0.0).astype(np.float32), {"units": "m"}),
            "elevation_source_index": (("along",), np.zeros(n_along, dtype=np.int8), {}),
        },
        coords={
            "along_m": (("along",), along, {"units": "m", "long_name": "distance from the start of the line"}),
            "height_agl_m": (("height_agl",), h, {"units": "m"}),
            "lat_deg": (("along",), np.full(n_along, lat0), {"units": "degrees_north"}),
            "lon_deg": (("along",), lon0 + along / (111_320.0 * np.cos(np.radians(lat0))), {"units": "degrees_east"}),
        },
        attrs={**_attrs(SECTION_SCHEMA), "tag_id": "tag-a", "start_lat_deg": lat0, "start_lon_deg": lon0,
               "end_lat_deg": lat0, "end_lon_deg": lon0 + length_m / (111_320.0 * np.cos(np.radians(lat0)))},
    )
    validate_section(ds)
    return ds
