"""Scenario and site files. Owned by the coordinator; implemented.

A scenario file describes one trial: the seed, the site, the tags (the truth), the receiver and
the propagation settings. It points at a site file, which can be shared by many scenarios.
Formats are given in docs/INTERFACES.md, "Scenario and site files", with examples in
scenarios/ and sites/.

Loading is strict: an unknown key is an error, because a misspelled unit suffix (height_m for
height_agl_m) would otherwise be silently ignored.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .types import CLUTTER_CLASSES, ClutterSpec, GeoPoint, GroundConstants

PATTERN_NAMES = ("isotropic", "half_wave_dipole", "short_dipole")
TERRAIN_MODELS = ("p1812", "itm")
DEM_SOURCES = ("copernicus_glo30", "file")


class ScenarioError(ValueError):
    """A scenario or site file is malformed. The message says which file and which key."""


@dataclass(frozen=True)
class Bounds:
    south_deg: float
    north_deg: float
    west_deg: float
    east_deg: float


@dataclass(frozen=True)
class SiteSpec:
    """One site: the area, its elevation data, its ground and its clutter.

    folder is the directory holding the site file; elevation tiles are cached in folder/dem/.
    Exactly one of ground_type and ground is set.
    """

    name: str
    folder: Path
    reference: GeoPoint
    bounds: Bounds
    dem_source: str
    dem_path: Path | None
    ground_type: str | None
    ground: GroundConstants | None
    clutter: ClutterSpec | None


@dataclass(frozen=True)
class TagSpec:
    """One tag as it really is (the truth), not as the operator configured it.

    eirp_dbm is the effective isotropic radiated power: transmit power plus antenna gain, the
    tag being treated as an isotropic radiator (DESIGN.md section 10).
    polarization_loss_max_db is the mismatch loss with a clear line of sight; 0 to ignore.
    extra holds the pulse and timing settings, which later waves read.
    """

    id: str
    position: GeoPoint
    height_agl_m: float
    frequency_hz: float
    eirp_dbm: float
    polarization: str = "vertical"
    polarization_loss_max_db: float = 0.0
    clutter: ClutterSpec | None = None
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class AntennaSpec:
    pattern: str  # one of PATTERN_NAMES, or a path to a pattern CSV
    mount: str  # "hanging" or "body_fixed"
    height_below_drone_m: float  # feed point below the drone's reported position, meters


@dataclass(frozen=True)
class ReceiverSpec:
    type: str
    noise_floor_dbm_per_hz: float
    cable_loss_db: float
    antenna: AntennaSpec


@dataclass(frozen=True)
class PropagationSpec:
    terrain_model: str = "p1812"
    blend_start_m: float = 250.0
    blend_end_m: float = 500.0
    location_pct: float = 50.0
    time_pct: float = 50.0


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    path: Path
    seed: int
    site: SiteSpec
    tags: tuple[TagSpec, ...]
    receiver: ReceiverSpec
    propagation: PropagationSpec
    fading: dict = field(default_factory=dict)


# --- helpers ------------------------------------------------------------------------------------


def _take(d: dict, where: str, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> dict:
    if not isinstance(d, dict):
        raise ScenarioError(f"{where}: expected a mapping, got {type(d).__name__}")
    unknown = set(d) - set(required) - set(optional)
    if unknown:
        raise ScenarioError(f"{where}: unknown key(s) {sorted(unknown)}; allowed: {sorted(required + optional)}")
    missing = [k for k in required if k not in d]
    if missing:
        raise ScenarioError(f"{where}: missing key(s) {missing}")
    return d


def _num(d: dict, key: str, where: str) -> float:
    v = d[key]
    # PyYAML reads exponent notation without a sign (150.123e6) as a string, so accept a string
    # that parses as a number.
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            pass
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ScenarioError(f"{where}.{key}: expected a number, got {v!r}")
    return float(v)


def _clutter(d: Any, where: str) -> ClutterSpec | None:
    if d is None:
        return None
    _take(d, where, ("clutter_class", "height_m"))
    if d["clutter_class"] not in CLUTTER_CLASSES:
        raise ScenarioError(f"{where}.clutter_class: {d['clutter_class']!r} is not one of {CLUTTER_CLASSES}")
    return ClutterSpec(d["clutter_class"], _num(d, "height_m", where))


def _read_yaml(path: Path) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except FileNotFoundError as e:
        raise ScenarioError(f"file not found: {path}") from e
    if not isinstance(data, dict):
        raise ScenarioError(f"{path}: top level must be a mapping")
    return data


# --- loaders ------------------------------------------------------------------------------------


def load_site(path: str | Path) -> SiteSpec:
    path = Path(path).resolve()
    d = _take(_read_yaml(path), str(path), ("name", "reference", "bounds", "dem"), ("ground_type", "ground", "clutter"))
    w = str(path)
    ref = _take(d["reference"], f"{w}.reference", ("lat_deg", "lon_deg"))
    b = _take(d["bounds"], f"{w}.bounds", ("south_deg", "north_deg", "west_deg", "east_deg"))
    bounds = Bounds(*(_num(b, k, f"{w}.bounds") for k in ("south_deg", "north_deg", "west_deg", "east_deg")))
    if not (bounds.south_deg < bounds.north_deg and bounds.west_deg < bounds.east_deg):
        raise ScenarioError(f"{w}.bounds: need south < north and west < east")
    dem = _take(d["dem"], f"{w}.dem", ("source",), ("path",))
    if dem["source"] not in DEM_SOURCES:
        raise ScenarioError(f"{w}.dem.source: {dem['source']!r} is not one of {DEM_SOURCES}")
    dem_path = None
    if dem["source"] == "file":
        if "path" not in dem:
            raise ScenarioError(f"{w}.dem: source 'file' needs a path")
        dem_path = (path.parent / dem["path"]).resolve()
    if ("ground_type" in d) == ("ground" in d):
        raise ScenarioError(f"{w}: give exactly one of ground_type and ground")
    ground = None
    if "ground" in d:
        g = _take(d["ground"], f"{w}.ground", ("relative_permittivity", "conductivity_s_per_m"))
        ground = GroundConstants(_num(g, "relative_permittivity", f"{w}.ground"), _num(g, "conductivity_s_per_m", f"{w}.ground"))
    return SiteSpec(
        name=str(d["name"]),
        folder=path.parent,
        reference=GeoPoint(_num(ref, "lat_deg", f"{w}.reference"), _num(ref, "lon_deg", f"{w}.reference")),
        bounds=bounds,
        dem_source=dem["source"],
        dem_path=dem_path,
        ground_type=d.get("ground_type"),
        ground=ground,
        clutter=_clutter(d.get("clutter"), f"{w}.clutter"),
    )


def _tag(t: dict, where: str) -> TagSpec:
    _take(
        t,
        where,
        ("id", "lat_deg", "lon_deg", "height_agl_m", "frequency_hz", "eirp_dbm"),
        ("polarization", "polarization_loss_max_db", "clutter", "pulse", "timing"),
    )
    pol = t.get("polarization", "vertical")
    if pol not in ("vertical", "horizontal"):
        raise ScenarioError(f"{where}.polarization: must be 'vertical' or 'horizontal'")
    h = _num(t, "height_agl_m", where)
    if h < 0:
        raise ScenarioError(f"{where}.height_agl_m: must be >= 0")
    return TagSpec(
        id=str(t["id"]),
        position=GeoPoint(_num(t, "lat_deg", where), _num(t, "lon_deg", where)),
        height_agl_m=h,
        frequency_hz=_num(t, "frequency_hz", where),
        eirp_dbm=_num(t, "eirp_dbm", where),
        polarization=pol,
        polarization_loss_max_db=_num(t, "polarization_loss_max_db", where) if "polarization_loss_max_db" in t else 0.0,
        clutter=_clutter(t.get("clutter"), f"{where}.clutter"),
        extra={k: t[k] for k in ("pulse", "timing") if k in t},
    )


def load_scenario(path: str | Path) -> ScenarioSpec:
    path = Path(path).resolve()
    w = str(path)
    d = _take(_read_yaml(path), w, ("name", "seed", "site", "tags", "receiver"), ("propagation", "fading"))
    seed = d["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ScenarioError(f"{w}.seed: must be a non-negative integer")
    site = load_site((path.parent / d["site"]).resolve())
    if not isinstance(d["tags"], list) or not d["tags"]:
        raise ScenarioError(f"{w}.tags: must be a non-empty list")
    tags = tuple(_tag(t, f"{w}.tags[{i}]") for i, t in enumerate(d["tags"]))
    ids = [t.id for t in tags]
    if len(set(ids)) != len(ids):
        raise ScenarioError(f"{w}.tags: tag ids must be unique, got {ids}")

    r = _take(d["receiver"], f"{w}.receiver", ("type", "noise_floor_dbm_per_hz", "antenna"), ("cable_loss_db",))
    a = _take(r["antenna"], f"{w}.receiver.antenna", ("pattern", "mount"), ("height_below_drone_m",))
    if a["mount"] not in ("hanging", "body_fixed"):
        raise ScenarioError(f"{w}.receiver.antenna.mount: must be 'hanging' or 'body_fixed'")
    pattern = str(a["pattern"])
    if pattern not in PATTERN_NAMES:
        pattern = str((path.parent / pattern).resolve())
    receiver = ReceiverSpec(
        type=str(r["type"]),
        noise_floor_dbm_per_hz=_num(r, "noise_floor_dbm_per_hz", f"{w}.receiver"),
        cable_loss_db=_num(r, "cable_loss_db", f"{w}.receiver") if "cable_loss_db" in r else 0.0,
        antenna=AntennaSpec(pattern, a["mount"], _num(a, "height_below_drone_m", f"{w}.receiver.antenna") if "height_below_drone_m" in a else 0.0),
    )

    p = _take(d.get("propagation", {}), f"{w}.propagation", (), ("terrain_model", "blend_start_m", "blend_end_m", "location_pct", "time_pct"))
    prop = PropagationSpec(**{k: (p[k] if k == "terrain_model" else _num(p, k, f"{w}.propagation")) for k in p})
    if prop.terrain_model not in TERRAIN_MODELS:
        raise ScenarioError(f"{w}.propagation.terrain_model: must be one of {TERRAIN_MODELS}")
    if not (0 <= prop.blend_start_m < prop.blend_end_m):
        raise ScenarioError(f"{w}.propagation: need 0 <= blend_start_m < blend_end_m")

    return ScenarioSpec(
        name=str(d["name"]),
        path=path,
        seed=seed,
        site=site,
        tags=tags,
        receiver=receiver,
        propagation=prop,
        fading=dict(d.get("fading") or {}),
    )
