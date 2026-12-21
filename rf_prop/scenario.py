"""Scenario and site files.

A scenario describes one case: the seed, the site, the transmitters (the truth), the receiver
and the propagation settings. It points at a site file, which many scenarios can share. The
formats are in docs/INTERFACES.md, "Scenario and site files"; tests/data has examples.

Projects that add their own keys (uavrt_sim's tag pulses and timing, say) read the YAML
themselves, take their keys out, and pass the rest to scenario_from_dict; their spec types
may subclass TransmitterSpec, ReceiverSpec and ScenarioSpec.

Loading is strict: an unknown key is an error, because a misspelled unit suffix (height_m for
height_agl_m) would otherwise be silently ignored.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import os

import yaml

from .types import CLUTTER_CLASSES, ClutterSpec, GeoPoint, GroundConstants

PATTERN_NAMES = ("isotropic", "half_wave_dipole", "short_dipole")
TERRAIN_MODELS = ("p1812", "itm")
ELEVATION_TYPES = ("copernicus_glo30", "file")
# EGM2008 geoid; UK Ordnance Datum Newlyn; NZ Vertical Datum 2016; US North American Vertical
# Datum of 1988. The terrain module converts each to EGM2008; add a datum here only with that.
VERTICAL_DATUMS = ("egm2008", "odn", "nzvd2016", "navd88")
SURFACE_KINDS = ("surface", "bare_earth")  # surface models include trees and buildings
IMAGERY_TYPES = ("xyz_tiles", "file")
# Names the viewer's --basemap option uses for itself; an imagery source may not take them.
RESERVED_IMAGERY_NAMES = ("hillshade", "none")


DATA_DIR_ENV = "RF_PROP_DATA"
# Before the split from uavrt_sim (2026-12-15) the data folder was $UAVRT_SIM_DATA, else
# ~/uavrt_sim_data. Both are still honored, so existing downloads are found where they are.
LEGACY_DATA_DIR_ENV = "UAVRT_SIM_DATA"
DEFAULT_DATA_DIR = "rf_prop_data"
LEGACY_DEFAULT_DATA_DIR = "uavrt_sim_data"


def data_dir() -> Path:
    """Where large site data lives (downloaded tiles, lidar files).

    $RF_PROP_DATA, else $UAVRT_SIM_DATA, else ~/rf_prop_data, unless only ~/uavrt_sim_data
    exists, in which case that. Outside any repository on purpose, so every checkout and
    worktree shares one copy.
    """
    for env in (DATA_DIR_ENV, LEGACY_DATA_DIR_ENV):
        if os.environ.get(env):
            return Path(os.environ[env]).expanduser().resolve()
    home = Path.home()
    new, old = home / DEFAULT_DATA_DIR, home / LEGACY_DEFAULT_DATA_DIR
    if not new.exists() and old.exists():
        return old.resolve()
    return new.expanduser().resolve()


class ScenarioError(ValueError):
    """A scenario or site file is malformed. The message says which file and which key."""


@dataclass(frozen=True)
class Bounds:
    south_deg: float
    north_deg: float
    west_deg: float
    east_deg: float


@dataclass(frozen=True)
class ElevationSource:
    """One elevation dataset available at a site.

    name: short label, unique within the site, used to pick sources in a scenario.
    type: one of ELEVATION_TYPES. "copernicus_glo30" is downloaded on demand; "file" is one or
        more local GeoTIFFs (for example a national lidar model's tiles), in any map projection.
    path: for type "file", a file or a glob pattern such as ".../ea_lidar_dtm_1m/*.tif"; a
        relative path in the site file is taken from the site's data folder. None otherwise.
    vertical_datum: one of VERTICAL_DATUMS. Heights are converted to EGM2008 when read.
    surface: one of SURFACE_KINDS. A "surface" model reports treetops in forest.
    """

    name: str
    type: str
    path: Path | None
    vertical_datum: str
    surface: str


@dataclass(frozen=True)
class ImagerySource:
    """A background picture of a site for the viewer (docs/INTERFACES.md section 7, "Imagery").

    Nothing computed depends on it. name: short label, unique within the site. type: one of
    IMAGERY_TYPES. license and attribution: shown on every page that uses the imagery.
    For "xyz_tiles": url, a tile address with {z}, {x} and {y} (Web Mercator tiles, as OpenStreetMap
    and most tile servers number them) and optionally {api_key}; max_zoom, the deepest zoom
    level to fetch; api_key_env, the name of the environment variable holding the key (the key itself
    is never in the site file). For "file": path, a georeferenced GeoTIFF or glob pattern, taken from
    the site's data folder when relative.
    """

    name: str
    type: str
    license: str
    attribution: str
    url: str | None = None
    max_zoom: int | None = None
    api_key_env: str | None = None
    path: Path | None = None


@dataclass(frozen=True)
class SiteSpec:
    """One site: the area, the elevation data available for it, its ground and its clutter.

    folder is the directory holding the site file. data_folder is where the site's large files
    live, data_dir()/<name>: lidar files and cached downloads, shared by every checkout.
    elevation_sources lists every dataset the site offers; default_elevation is the priority
    order used when a scenario does not choose. Exactly one of ground_type and ground is set.
    refractivity_lapse_n_units_per_km and sea_level_refractivity_n_units are the median
    refractivity values from the ITU-R P.1812 maps at the site (dN and N0), or None to use the
    ITU's global reference values.
    """

    name: str
    folder: Path
    reference: GeoPoint
    bounds: Bounds
    elevation_sources: tuple[ElevationSource, ...]
    default_elevation: tuple[str, ...]
    ground_type: str | None
    ground: GroundConstants | None
    clutter: ClutterSpec | None
    data_folder: Path | None = None
    refractivity_lapse_n_units_per_km: float | None = None
    sea_level_refractivity_n_units: float | None = None
    imagery_sources: tuple[ImagerySource, ...] = ()


@dataclass(frozen=True)
class CoverSpec:
    """Vegetation over and around a transmitter, as ITU-R P.833-10 section 2.1 describes a
    terminal in woodland (docs/INTERFACES.md section 6, rule 9). cover.py turns it into a loss.

    canopy_height_m: height of the vegetation's top above the ground at the transmitter.
    extent_m: how far the vegetation reaches from the transmitter horizontally; None for no
      limit (extensive woodland). A bush is a few meters; a forest, None.
    specific_attenuation_db_per_m: gamma in P.833-10 equation (1); None for the default.
    max_attenuation_db: A_m in P.833-10 equation (1); None for the default, from equation (2).
    """

    canopy_height_m: float
    extent_m: float | None = None
    specific_attenuation_db_per_m: float | None = None
    max_attenuation_db: float | None = None


@dataclass(frozen=True)
class TransmitterSpec:
    """One transmitter as it really is (the truth).

    position: latitude and longitude; height_agl_m is above the ground there.
    eirp_dbm: effective isotropic radiated power, transmit power plus antenna gain, the
      transmitter being treated as an isotropic radiator (its pattern is not modeled).
    polarization: "vertical" or "horizontal", for the ground reflection and the far model.
    polarization_loss_max_db: the mismatch loss with the receiving antenna with a clear line of
      sight, applied in full; 0 to ignore.
    cover: vegetation over the transmitter, for the loss at the transmitter (INTERFACES section
      6, rule 9); None in the open. clutter is an older field that no model reads; use cover.
    pattern: the transmitter's own `pattern` block (docs/INTERFACES.md section 15), kept as given
      and checked by transmitter_pattern.TransmitterPattern; None when the transmitter has none.
    """

    id: str
    position: GeoPoint
    height_agl_m: float
    frequency_hz: float
    eirp_dbm: float
    polarization: str = "vertical"
    polarization_loss_max_db: float = 0.0
    clutter: ClutterSpec | None = None
    cover: CoverSpec | None = None
    pattern: dict | None = None


@dataclass(frozen=True)
class AntennaSpec:
    pattern: str  # one of PATTERN_NAMES, or a path to a pattern CSV
    mount: str  # "hanging" or "body_fixed"
    height_below_platform_m: float  # feed point below the platform's reported position, meters


@dataclass(frozen=True)
class ReceiverSpec:
    """The receiver on the airborne platform: its noise, its cable and its antenna."""

    type: str
    noise_floor_dbm_per_hz: float
    cable_loss_db: float
    antenna: AntennaSpec


@dataclass(frozen=True)
class PropagationSpec:
    """How propagation is computed for this trial.

    elevation: the site's elevation sources to use, in priority order: each point takes its
    height from the first source that covers it. Empty means the site's default_elevation.
    path_clutter: whether the terrain model puts the site's clutter on the path's profile. Off by
    default since December 2026: with the receiver above, the path is mostly clear, and the
    cover at the transmitter is its own loss (TransmitterSpec.cover). On reproduces task w2-2's runs.
    """

    elevation: tuple[str, ...] = ()
    terrain_model: str = "p1812"
    blend_start_m: float = 250.0
    blend_end_m: float = 500.0
    location_pct: float = 50.0
    time_pct: float = 50.0
    path_clutter: bool = False


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    path: Path
    seed: int
    site: SiteSpec
    transmitters: tuple[TransmitterSpec, ...]
    receiver: ReceiverSpec
    propagation: PropagationSpec
    fading: dict = field(default_factory=dict)
    # The `transmitter_pattern` section (docs/INTERFACES.md section 15), kept as given and checked
    # by transmitter_pattern.TransmitterPattern, as `fading` is by fading.FadingField.
    transmitter_pattern: dict = field(default_factory=dict)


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


def _source_order(v: Any, available: list[str], where: str) -> tuple[str, ...]:
    if not isinstance(v, list) or not v:
        raise ScenarioError(f"{where}: must be a non-empty list of elevation source names")
    unknown = [n for n in v if n not in available]
    if unknown:
        raise ScenarioError(f"{where}: unknown elevation source(s) {unknown}; the site offers {available}")
    if len(set(v)) != len(v):
        raise ScenarioError(f"{where}: a source is listed twice")
    return tuple(str(n) for n in v)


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
    d = _take(
        _read_yaml(path),
        str(path),
        ("name", "reference", "bounds", "elevation_sources", "default_elevation"),
        ("ground_type", "ground", "clutter", "refractivity", "imagery_sources"),
    )
    w = str(path)
    data_folder = data_dir() / str(d["name"])
    ref = _take(d["reference"], f"{w}.reference", ("lat_deg", "lon_deg"))
    b = _take(d["bounds"], f"{w}.bounds", ("south_deg", "north_deg", "west_deg", "east_deg"))
    bounds = Bounds(*(_num(b, k, f"{w}.bounds") for k in ("south_deg", "north_deg", "west_deg", "east_deg")))
    if not (bounds.south_deg < bounds.north_deg and bounds.west_deg < bounds.east_deg):
        raise ScenarioError(f"{w}.bounds: need south < north and west < east")
    if not isinstance(d["elevation_sources"], list) or not d["elevation_sources"]:
        raise ScenarioError(f"{w}.elevation_sources: must be a non-empty list")
    sources = []
    for i, e in enumerate(d["elevation_sources"]):
        where = f"{w}.elevation_sources[{i}]"
        _take(e, where, ("name", "type", "vertical_datum", "surface"), ("path",))
        if e["type"] not in ELEVATION_TYPES:
            raise ScenarioError(f"{where}.type: {e['type']!r} is not one of {ELEVATION_TYPES}")
        if e["vertical_datum"] not in VERTICAL_DATUMS:
            raise ScenarioError(f"{where}.vertical_datum: {e['vertical_datum']!r} is not one of {VERTICAL_DATUMS}")
        if e["surface"] not in SURFACE_KINDS:
            raise ScenarioError(f"{where}.surface: {e['surface']!r} is not one of {SURFACE_KINDS}")
        if (e["type"] == "file") != ("path" in e):
            raise ScenarioError(f"{where}: type 'file' needs a path, and only type 'file' takes one")
        src_path = (data_folder / os.path.expanduser(str(e["path"]))) if "path" in e else None
        sources.append(ElevationSource(str(e["name"]), e["type"], src_path, e["vertical_datum"], e["surface"]))
    names = [e.name for e in sources]
    if len(set(names)) != len(names):
        raise ScenarioError(f"{w}.elevation_sources: names must be unique, got {names}")
    default_elevation = _source_order(d["default_elevation"], names, f"{w}.default_elevation")
    if ("ground_type" in d) == ("ground" in d):
        raise ScenarioError(f"{w}: give exactly one of ground_type and ground")
    ground = None
    if "ground" in d:
        g = _take(d["ground"], f"{w}.ground", ("relative_permittivity", "conductivity_s_per_m"))
        ground = GroundConstants(_num(g, "relative_permittivity", f"{w}.ground"), _num(g, "conductivity_s_per_m", f"{w}.ground"))
    lapse = n0 = None
    if "refractivity" in d:
        rf = _take(d["refractivity"], f"{w}.refractivity", ("lapse_n_units_per_km", "sea_level_n_units"))
        lapse = _num(rf, "lapse_n_units_per_km", f"{w}.refractivity")
        n0 = _num(rf, "sea_level_n_units", f"{w}.refractivity")
    return SiteSpec(
        name=str(d["name"]),
        folder=path.parent,
        reference=GeoPoint(_num(ref, "lat_deg", f"{w}.reference"), _num(ref, "lon_deg", f"{w}.reference")),
        bounds=bounds,
        elevation_sources=tuple(sources),
        default_elevation=default_elevation,
        ground_type=d.get("ground_type"),
        ground=ground,
        clutter=_clutter(d.get("clutter"), f"{w}.clutter"),
        data_folder=data_folder,
        refractivity_lapse_n_units_per_km=lapse,
        sea_level_refractivity_n_units=n0,
        imagery_sources=_imagery_sources(d.get("imagery_sources"), data_folder, w),
    )


def _imagery_sources(v: Any, data_folder: Path, w: str) -> tuple[ImagerySource, ...]:
    """The site's imagery_sources (docs/INTERFACES.md section 7); () when the key is absent."""
    if v is None:
        return ()
    if not isinstance(v, list):
        raise ScenarioError(f"{w}.imagery_sources: must be a list")
    out = []
    for i, e in enumerate(v):
        where = f"{w}.imagery_sources[{i}]"
        common = ("name", "type", "license", "attribution")
        if not isinstance(e, dict) or e.get("type") not in IMAGERY_TYPES:
            got = e.get("type") if isinstance(e, dict) else e
            raise ScenarioError(f"{where}.type: {got!r} is not one of {IMAGERY_TYPES}")
        if e["type"] == "xyz_tiles":
            _take(e, where, common + ("url", "max_zoom"), ("api_key_env",))
        else:
            _take(e, where, common + ("path",))
        for k in common:
            if not isinstance(e[k], str) or not e[k].strip():
                raise ScenarioError(f"{where}.{k}: must be a non-empty string")
        name = e["name"]
        if name in RESERVED_IMAGERY_NAMES:
            raise ScenarioError(f"{where}.name: {name!r} is reserved for the viewer; choose another name")
        if e["type"] == "file":
            out.append(ImagerySource(name, "file", e["license"], e["attribution"],
                                     path=data_folder / os.path.expanduser(str(e["path"]))))
            continue
        url = e["url"]
        if not isinstance(url, str) or not all(f"{{{k}}}" in url for k in ("z", "x", "y")):
            raise ScenarioError(f"{where}.url: must contain {{z}}, {{x}} and {{y}}, got {url!r}")
        if not url.startswith(("https://", "http://")):
            raise ScenarioError(f"{where}.url: must start with https:// or http://")
        mz = e["max_zoom"]
        if isinstance(mz, bool) or not isinstance(mz, int) or not 0 <= mz <= 24:
            raise ScenarioError(f"{where}.max_zoom: must be a whole number from 0 to 24, got {mz!r}")
        key_env = e.get("api_key_env")
        if ("{api_key}" in url) != (key_env is not None):
            raise ScenarioError(f"{where}: a url with {{api_key}} needs api_key_env, and api_key_env needs {{api_key}} in the url")
        if key_env is not None and (not isinstance(key_env, str) or not key_env.strip()):
            raise ScenarioError(f"{where}.api_key_env: must be the name of an environment variable")
        out.append(ImagerySource(name, "xyz_tiles", e["license"], e["attribution"], url=url, max_zoom=mz,
                                 api_key_env=key_env))
    names = [s.name for s in out]
    if len(set(names)) != len(names):
        raise ScenarioError(f"{w}.imagery_sources: names must be unique, got {names}")
    return tuple(out)


def _transmitter(t: dict, where: str) -> TransmitterSpec:
    _take(
        t,
        where,
        ("id", "lat_deg", "lon_deg", "height_agl_m", "frequency_hz", "eirp_dbm"),
        ("polarization", "polarization_loss_max_db", "clutter", "cover", "pattern"),
    )
    pol = t.get("polarization", "vertical")
    if pol not in ("vertical", "horizontal"):
        raise ScenarioError(f"{where}.polarization: must be 'vertical' or 'horizontal'")
    h = _num(t, "height_agl_m", where)
    if h < 0:
        raise ScenarioError(f"{where}.height_agl_m: must be >= 0")
    return TransmitterSpec(
        id=str(t["id"]),
        position=GeoPoint(_num(t, "lat_deg", where), _num(t, "lon_deg", where)),
        height_agl_m=h,
        frequency_hz=_num(t, "frequency_hz", where),
        eirp_dbm=_num(t, "eirp_dbm", where),
        polarization=pol,
        polarization_loss_max_db=_num(t, "polarization_loss_max_db", where) if "polarization_loss_max_db" in t else 0.0,
        clutter=_clutter(t.get("clutter"), f"{where}.clutter"),
        cover=_cover(t.get("cover"), f"{where}.cover"),
        pattern=_pattern_block(t.get("pattern"), f"{where}.pattern"),
    )


def _pattern_block(d: Any, where: str) -> dict | None:
    """A transmitter's `pattern` block, kept as given; transmitter_pattern.py checks its contents."""
    if d is None:
        return None
    if not isinstance(d, dict):
        raise ScenarioError(f"{where}: expected a mapping, got {type(d).__name__}")
    return dict(d)


def _cover(d: Any, where: str) -> CoverSpec | None:
    if d is None:
        return None
    _take(d, where, ("canopy_height_m",), ("extent_m", "specific_attenuation_db_per_m", "max_attenuation_db"))
    vals = {k: (_num(d, k, where) if d.get(k) is not None else None)
            for k in ("canopy_height_m", "extent_m", "specific_attenuation_db_per_m", "max_attenuation_db")}
    for k, v in vals.items():
        if v is not None and v < 0:
            raise ScenarioError(f"{where}.{k}: must be >= 0")
    return CoverSpec(**vals)


def load_scenario(path: str | Path) -> ScenarioSpec:
    """Read and check a scenario file (docs/INTERFACES.md, "Scenario and site files")."""
    path = Path(path).resolve()
    return scenario_from_dict(_read_yaml(path), path)


def scenario_from_dict(d: dict, path: str | Path) -> ScenarioSpec:
    """A scenario from its parsed YAML. path is where it was read from: relative site and pattern
    paths are taken from its folder, and error messages name it."""
    path = Path(path).resolve()
    w = str(path)
    d = _take(d, w, ("name", "seed", "site", "transmitters", "receiver"), ("propagation", "fading", "transmitter_pattern"))
    seed = d["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ScenarioError(f"{w}.seed: must be a non-negative integer")
    site = load_site((path.parent / d["site"]).resolve())
    if not isinstance(d["transmitters"], list) or not d["transmitters"]:
        raise ScenarioError(f"{w}.transmitters: must be a non-empty list")
    transmitters = tuple(_transmitter(t, f"{w}.transmitters[{i}]") for i, t in enumerate(d["transmitters"]))
    ids = [t.id for t in transmitters]
    if len(set(ids)) != len(ids):
        raise ScenarioError(f"{w}.transmitters: ids must be unique, got {ids}")

    r = _take(d["receiver"], f"{w}.receiver", ("type", "noise_floor_dbm_per_hz", "antenna"), ("cable_loss_db",))
    a = _take(r["antenna"], f"{w}.receiver.antenna", ("pattern", "mount"), ("height_below_platform_m",))
    if a["mount"] not in ("hanging", "body_fixed"):
        raise ScenarioError(f"{w}.receiver.antenna.mount: must be 'hanging' or 'body_fixed'")
    pattern = str(a["pattern"])
    if pattern not in PATTERN_NAMES:
        pattern = str((path.parent / pattern).resolve())
    receiver = ReceiverSpec(
        type=str(r["type"]),
        noise_floor_dbm_per_hz=_num(r, "noise_floor_dbm_per_hz", f"{w}.receiver"),
        cable_loss_db=_num(r, "cable_loss_db", f"{w}.receiver") if "cable_loss_db" in r else 0.0,
        antenna=AntennaSpec(pattern, a["mount"], _num(a, "height_below_platform_m", f"{w}.receiver.antenna") if "height_below_platform_m" in a else 0.0),
    )

    p = _take(
        d.get("propagation", {}),
        f"{w}.propagation",
        (),
        ("elevation", "terrain_model", "blend_start_m", "blend_end_m", "location_pct", "time_pct", "path_clutter"),
    )
    available = [e.name for e in site.elevation_sources]
    kwargs: dict[str, Any] = {}
    for k in p:
        if k == "elevation":
            kwargs[k] = _source_order(p[k], available, f"{w}.propagation.elevation")
        elif k == "terrain_model":
            kwargs[k] = p[k]
        elif k == "path_clutter":
            if not isinstance(p[k], bool):
                raise ScenarioError(f"{w}.propagation.path_clutter: must be true or false")
            kwargs[k] = p[k]
        else:
            kwargs[k] = _num(p, k, f"{w}.propagation")
    prop = PropagationSpec(**kwargs)
    if prop.terrain_model not in TERRAIN_MODELS:
        raise ScenarioError(f"{w}.propagation.terrain_model: must be one of {TERRAIN_MODELS}")
    if not (0 <= prop.blend_start_m < prop.blend_end_m):
        raise ScenarioError(f"{w}.propagation: need 0 <= blend_start_m < blend_end_m")

    return ScenarioSpec(
        name=str(d["name"]),
        path=path,
        seed=seed,
        site=site,
        transmitters=transmitters,
        receiver=receiver,
        propagation=prop,
        fading=dict(d.get("fading") or {}),
        transmitter_pattern=dict(d.get("transmitter_pattern") or {}),
    )


def elevation_order(scenario: ScenarioSpec) -> tuple[str, ...]:
    """The elevation sources this scenario uses, in priority order (its own choice, else the site's)."""
    return scenario.propagation.elevation or scenario.site.default_elevation


def with_elevation(scenario: ScenarioSpec, names: list[str] | tuple[str, ...]) -> ScenarioSpec:
    """A copy of the scenario using a different elevation source order. For code that sweeps or
    compares sources; the names must be among the site's elevation_sources."""
    available = [e.name for e in scenario.site.elevation_sources]
    order = _source_order(list(names), available, f"{scenario.path}: with_elevation")
    return replace(scenario, propagation=replace(scenario.propagation, elevation=order))
