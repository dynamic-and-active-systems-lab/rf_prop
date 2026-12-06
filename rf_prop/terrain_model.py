"""Terrain-specific path loss from an established model. Owned by task w1-3.

Wraps Py1812 (https://github.com/eeveetza/Py1812), the Python translation of the ITU's own
MATLAB reference code for Recommendation ITU-R P.1812-8 (09/2025), both written by Ivica
Stevanovic of the Swiss Federal Office of Communications (OFCOM). This module converts units and
data structures and nothing else: every loss comes from Py1812.P1812.bt_loss. It is checked
against the ITU's published validation examples in tests/test_terrain_model.py.

NTIA's ITM (model="itm") is not wrapped; see terrain_loss.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import io
import logging
import math
import sys
from dataclasses import asdict, dataclass
from typing import Any, Literal
from unittest import mock

import numpy as np

from .types import CLUTTER_CLASSES, Polarization, TerrainLossResult, TerrainProfile

logger = logging.getLogger(__name__)

TerrainModelName = Literal["p1812", "itm"]

# --- Validity range of ITU-R P.1812-8 -----------------------------------------------------------
# Frequency, time and location percentages, latitudes and antenna heights: P.1812-8, Annex 1,
# section 3.1, Table 1. Path length: P.1812-8, Scope and Annex 1 section 1 ("path lengths from
# 0.25 km up to about 3 000 km").
P1812_FREQUENCY_MIN_HZ = 30e6
P1812_FREQUENCY_MAX_HZ = 6e9
P1812_DISTANCE_MIN_M = 250.0
P1812_DISTANCE_MAX_M = 3_000_000.0
P1812_HEIGHT_MIN_AGL_M = 1.0
P1812_HEIGHT_MAX_AGL_M = 3000.0
P1812_TIME_MIN_PCT = 1.0
P1812_TIME_MAX_PCT = 50.0
P1812_LOCATION_MIN_PCT = 1.0
P1812_LOCATION_MAX_PCT = 99.0
P1812_LATITUDE_MAX_DEG = 80.0

# Py1812 refuses profiles with 4 or fewer points (P1812.py, bt_loss: "The number of points in
# path profile should be larger than 4"). P.1812-8 Annex 1 section 3.2 itself asks only n >= 3.
PY1812_MIN_POINTS = 5

# --- Refractivity ---------------------------------------------------------------------------------
# P.1812 wants dN, the average refractivity lapse rate through the lowest 1 km (N-units/km), and
# N0, the sea-level surface refractivity (N-units), at the path center (P.1812-8 Annex 1 section
# 3.5). The Recommendation takes both from its digital maps DN50.txt and N050.txt, which the ITU
# forbids redistributing, so a site file carries its own median values, looked up once from the
# maps (docs/INTERFACES.md section 7), and the caller passes them to terrain_loss. Where a value
# is not given, this module uses the global reference atmosphere of ITU-R P.453-14 section 2.1,
# equation (11): N(h) = N0 exp(-h / h0) with N0 = 315 N-units and h0 = 7.35 km. The lapse rate over
# the lowest kilometer is then N(0) - N(1 km) = 315 (1 - exp(-1 / 7.35)) = 40.1 N-units/km.
REFERENCE_N0 = 315.0
REFERENCE_SCALE_HEIGHT_KM = 7.35
REFERENCE_DN = REFERENCE_N0 * (1.0 - math.exp(-1.0 / REFERENCE_SCALE_HEIGHT_KM))

# Range of the values the ITU maps contain. P.1812-8 Annex 1 section 3.5 and Table 4 name the maps
# DN50.txt and N050.txt (1.5 degree grid, whole globe) and read a site's value by bilinear
# interpolation between the four nearest grid points (ITU-R P.1144), so no value read from the
# maps lies outside the grid's extremes. The extremes of the grid, in the Recommendation's own zip
# R-REC-P.1812-8-202509-I!!ZIP-E.zip: dN 24.579 to 79.898 N-units/km, N0 294.251 to 389.136
# N-units (read from DN50.TXT and N050.TXT with numpy.loadtxt, 2026-12-06; zip SHA-256
# d3a51f29...8c5686). The zip's ReadMe.doc (Tables 1 and 2, "Extreme value", WRPM map) gives
# dN 24.6 to 79.9 and N0 295 to 389, which agree except that its N0 minimum is 0.7 above the
# grid's; the grid is what Py1812 interpolates, so it sets the limits. The limits below are the
# grid's extremes rounded outward to 0.1 N-unit, the precision of the site files.
MAP_REFRACTIVITY_LAPSE_MIN_N_UNITS_PER_KM = 24.5
MAP_REFRACTIVITY_LAPSE_MAX_N_UNITS_PER_KM = 79.9
MAP_SEA_LEVEL_REFRACTIVITY_MIN_N_UNITS = 294.2
MAP_SEA_LEVEL_REFRACTIVITY_MAX_N_UNITS = 389.2

_REFERENCE_ATMOSPHERE = "ITU-R P.453-14 reference atmosphere (N0 = 315, h0 = 7.35 km)"
_GIVEN_BY_CALLER = "given by caller"

# Radio-climatic zone 4 is "inland" (P.1812-8 Annex 1 section 3.6, Table 3). TerrainProfile does
# not carry the zone, and "sea" in P.1812 means a water body at least 100 km across, so every
# point is treated as inland. The distance from each terminal to the coast takes Py1812's default,
# 500 km, which is what "no coast nearby" means to the model.
INLAND_ZONE = 4
DEFAULT_COAST_DISTANCE_KM = 500.0

# --- Clutter ----------------------------------------------------------------------------------
# Representative clutter height for each coarse class, used only where the profile gives a class
# but no height. P.1812-8 Annex 1 section 3.2.1, Table 2 ("Default representative clutter height
# values"): Water/sea 0, Open/rural 0, Suburban 10, Urban/trees/forest 15, Dense urban 20 m.
# Table 2 has no row for scrub or grass; both are mapped to Open/rural.
CLUTTER_TO_P1812: dict[str, tuple[str, float]] = {
    "open": ("Open/rural", 0.0),
    "grass": ("Open/rural", 0.0),
    "scrub": ("Open/rural", 0.0),
    "forest": ("Urban/trees/forest", 15.0),
    "suburban": ("Suburban", 10.0),
    "urban": ("Urban/trees/forest", 15.0),
    "water": ("Water/sea", 0.0),
}
assert set(CLUTTER_TO_P1812) == set(CLUTTER_CLASSES)

# --- Location variability -------------------------------------------------------------------------
# Prediction resolution w_a for the location-variability standard deviation, P.1812-8 Annex 1
# section 4.7, equation (64). Used only when location_pct differs from 50; simulator code always
# passes 50 (docs/INTERFACES.md section 5), where the location term is exactly zero. 100 m is the
# area behind the values of P.1812-8 Table 6.
LOCATION_VARIABILITY_RESOLUTION_M = 100.0

_POLARIZATION_CODE = {"horizontal": 1, "vertical": 2}  # Py1812 bt_loss argument "pol"


@dataclass(frozen=True)
class P1812Inputs:
    """Arguments to Py1812.P1812.bt_loss, in its own units and names (km, GHz, meters amsl)."""

    f: float  # frequency, GHz
    p: float  # time percentage, %
    d: tuple[float, ...]  # distance of each profile point from the transmitter, km
    h: tuple[float, ...]  # terrain height of each point above mean sea level, m
    R: tuple[float, ...]  # representative clutter height of each point, m
    zone: tuple[int, ...]  # radio-climatic zone of each point (1 sea, 3 coastal land, 4 inland)
    htg: float  # transmitter antenna height above ground, m
    hrg: float  # receiver antenna height above ground, m
    pol: int  # 1 horizontal, 2 vertical
    phi_t: float  # transmitter latitude, degrees
    phi_r: float  # receiver latitude, degrees
    lam_t: float  # transmitter longitude, degrees
    lam_r: float  # receiver longitude, degrees
    pL: float  # location percentage, %
    sigmaL: float  # location variability standard deviation, dB
    DN: float  # refractivity lapse rate in the lowest 1 km, N-units/km
    N0: float  # sea-level surface refractivity, N-units
    dct: float  # distance over land from the transmitter to the coast, km
    dcr: float  # distance over land from the receiver to the coast, km
    flag4: int = 0  # 0: use the terrain profile for spherical-Earth diffraction


def terrain_loss(
    profile: TerrainProfile,
    frequency_hz: float,
    tx_height_agl_m: float,
    rx_height_agl_m: float,
    polarization: Polarization,
    location_pct: float = 50.0,
    time_pct: float = 50.0,
    model: TerrainModelName = "p1812",
    refractivity_lapse_n_units_per_km: float | None = None,
    sea_level_refractivity_n_units: float | None = None,
) -> TerrainLossResult:
    """Basic transmission loss over one terrain profile, between isotropic antennas.

    tx is the tag, at index 0 of the profile; rx is the drone, at the last index. Heights are
    above the ground at each end. Call with location_pct=50 so the model's own location
    variability is not added on top of the simulator's shadowing (DESIGN.md section 8).
    Inputs outside the model's validated range are still evaluated and flagged in the result.

    Exceptions to "evaluated and flagged", because the reference code refuses them and this
    wrapper does not alter the reference: an antenna height outside 1 to 3000 m (contract
    section 9, gap 1), a time percentage outside 1 to 50, and a profile with fewer than 5
    points. Each raises ValueError naming the argument.

    refractivity_lapse_n_units_per_km (dN) and sea_level_refractivity_n_units (N0) are the
    site's median values from the ITU-R P.1812 maps (SiteSpec carries them). Each that is None
    takes the ITU-R P.453-14 reference value instead (dN 40.1, N0 315), independently of the
    other. A value outside the range the maps contain (dN 24.5 to 79.9 N-units/km, N0 294.2 to
    389.2 N-units) raises ValueError naming the argument.

    notes holds "inputs" (exactly what was passed to Py1812, after unit conversion),
    "reference_log" (every intermediate quantity Py1812 reports, keyed by its name in P.1812-8,
    such as "Lbfs" for free-space loss or "Ld50" for median diffraction loss), "validity_problems"
    (why in_validity_range is False, empty otherwise), "implementation", "refractivity" (the dN
    and N0 used and where each came from) and "refractivity_source" (the same in one line).
    """
    if model == "itm":
        raise NotImplementedError(
            "NTIA ITM is not wrapped: NTIA publishes it as C++ source with Windows DLLs and a .NET "
            "wrapper only, no Python bindings (github.com/NTIA/itm, v1.4). See "
            "docs/reports/w1-3-terrain-model.md."
        )
    if model != "p1812":
        raise ValueError(f"model must be 'p1812' or 'itm', got {model!r}")

    inputs, problems = p1812_inputs(
        profile,
        frequency_hz,
        tx_height_agl_m,
        rx_height_agl_m,
        polarization,
        location_pct,
        time_pct,
        refractivity_lapse_n_units_per_km,
        sea_level_refractivity_n_units,
    )
    refractivity = _refractivity_note(
        inputs.DN,
        inputs.N0,
        lapse_given=refractivity_lapse_n_units_per_km is not None,
        sea_level_given=sea_level_refractivity_n_units is not None,
    )
    return run_p1812(inputs, problems, refractivity)


def p1812_inputs(
    profile: TerrainProfile,
    frequency_hz: float,
    tx_height_agl_m: float,
    rx_height_agl_m: float,
    polarization: Polarization,
    location_pct: float = 50.0,
    time_pct: float = 50.0,
    refractivity_lapse_n_units_per_km: float | None = None,
    sea_level_refractivity_n_units: float | None = None,
) -> tuple[P1812Inputs, list[str]]:
    """Convert terrain_loss arguments into Py1812's inputs. Returns (inputs, validity problems).

    Raises ValueError for impossible inputs, for inputs the reference code refuses, and for
    refractivity outside the range of the ITU maps.
    """
    distance_m = np.asarray(profile.distance_m, dtype=float)
    ground_amsl_m = np.asarray(profile.ground_amsl_m, dtype=float)
    n = len(distance_m)

    # Physically impossible inputs (docs/INTERFACES.md section 4).
    if not np.all(np.isfinite(distance_m)) or not np.all(np.isfinite(ground_amsl_m)):
        raise ValueError("profile.distance_m and profile.ground_amsl_m must be finite")
    if distance_m[0] != 0.0:
        raise ValueError(f"profile.distance_m must start at 0 (the tag), got {distance_m[0]}")
    if not (frequency_hz > 0):
        raise ValueError(f"frequency_hz must be positive, got {frequency_hz}")
    for name, value in (("tx_height_agl_m", tx_height_agl_m), ("rx_height_agl_m", rx_height_agl_m)):
        if not (value >= 0):
            raise ValueError(f"{name} must be zero or more, got {value}")
    if not (0 < location_pct < 100):
        raise ValueError(f"location_pct must be between 0 and 100 exclusive, got {location_pct}")
    if polarization not in _POLARIZATION_CODE:
        raise ValueError(f"polarization must be 'vertical' or 'horizontal', got {polarization!r}")

    # Refractivity: the site's map values where given, else the reference atmosphere.
    dn = _map_refractivity(
        "refractivity_lapse_n_units_per_km",
        refractivity_lapse_n_units_per_km,
        REFERENCE_DN,
        MAP_REFRACTIVITY_LAPSE_MIN_N_UNITS_PER_KM,
        MAP_REFRACTIVITY_LAPSE_MAX_N_UNITS_PER_KM,
    )
    n0 = _map_refractivity(
        "sea_level_refractivity_n_units",
        sea_level_refractivity_n_units,
        REFERENCE_N0,
        MAP_SEA_LEVEL_REFRACTIVITY_MIN_N_UNITS,
        MAP_SEA_LEVEL_REFRACTIVITY_MAX_N_UNITS,
    )

    # Possible inputs that Py1812 (and the ITU's MATLAB reference) refuse with an error.
    for name, value in (("tx_height_agl_m", tx_height_agl_m), ("rx_height_agl_m", rx_height_agl_m)):
        if not (P1812_HEIGHT_MIN_AGL_M <= value <= P1812_HEIGHT_MAX_AGL_M):
            raise ValueError(
                f"{name} = {value} m is outside P.1812-8's 1 to 3000 m (Table 1), and the reference "
                "implementation refuses it. Antennas below 1 m are open question 1 in "
                "docs/INTERFACES.md section 9."
            )
    if not (P1812_TIME_MIN_PCT <= time_pct <= P1812_TIME_MAX_PCT):
        raise ValueError(
            f"time_pct = {time_pct} is outside P.1812-8's 1 to 50% (Table 1), and the reference "
            "implementation refuses it"
        )
    if n < PY1812_MIN_POINTS:
        raise ValueError(
            f"profile has {n} points; the P.1812 reference implementation needs at least "
            f"{PY1812_MIN_POINTS}. Use a finer profile spacing for short paths."
        )

    # Possible inputs outside the validated range: evaluated and flagged.
    problems: list[str] = []
    path_length_m = float(distance_m[-1])
    if not (P1812_FREQUENCY_MIN_HZ <= frequency_hz <= P1812_FREQUENCY_MAX_HZ):
        problems.append(f"frequency {frequency_hz} Hz outside 30 MHz to 6 GHz")
    if not (P1812_DISTANCE_MIN_M <= path_length_m <= P1812_DISTANCE_MAX_M):
        problems.append(f"path length {path_length_m} m outside 250 m to 3000 km")
    if not (P1812_LOCATION_MIN_PCT <= location_pct <= P1812_LOCATION_MAX_PCT):
        problems.append(f"location_pct {location_pct} outside 1 to 99%")
    for name, lat in (("tag", profile.lat_deg[0]), ("drone", profile.lat_deg[-1])):
        if abs(float(lat)) > P1812_LATITUDE_MAX_DEG:
            problems.append(f"{name} latitude {float(lat)} deg outside -80 to 80 deg")

    clutter_m = _clutter_heights_m(profile)

    # Location variability: P.1812-8 Annex 1 section 4.7, equation (64) for sigma_L and equation
    # (65) for its height dependence u(h) at the receiver, with R the clutter height there.
    # Applied only away from the median; at pL = 50 the location term of equation (69) is zero.
    if location_pct == 50.0:
        sigma_l_db = 0.0
    else:
        f_ghz = frequency_hz / 1e9
        sigma_l_db = (0.024 * f_ghz + 0.52) * LOCATION_VARIABILITY_RESOLUTION_M**0.28  # eq (64)
        r_rx_m = float(clutter_m[-1])
        if rx_height_agl_m < r_rx_m:  # eq (65)
            u_h = 1.0
        elif rx_height_agl_m < r_rx_m + 10.0:
            u_h = 1.0 - (rx_height_agl_m - r_rx_m) / 10.0
        else:
            u_h = 0.0
        sigma_l_db *= u_h

    inputs = P1812Inputs(
        f=float(frequency_hz) / 1e9,
        p=float(time_pct),
        d=tuple((distance_m / 1000.0).tolist()),
        h=tuple(ground_amsl_m.tolist()),
        R=tuple(clutter_m.tolist()),
        zone=(INLAND_ZONE,) * n,
        htg=float(tx_height_agl_m),
        hrg=float(rx_height_agl_m),
        pol=_POLARIZATION_CODE[polarization],
        phi_t=float(profile.lat_deg[0]),
        phi_r=float(profile.lat_deg[-1]),
        lam_t=float(profile.lon_deg[0]),
        lam_r=float(profile.lon_deg[-1]),
        pL=float(location_pct),
        sigmaL=float(sigma_l_db),
        DN=dn,
        N0=n0,
        dct=DEFAULT_COAST_DISTANCE_KM,
        dcr=DEFAULT_COAST_DISTANCE_KM,
    )
    return inputs, problems


def run_p1812(
    inputs: P1812Inputs,
    validity_problems: list[str] | None = None,
    refractivity: dict[str, Any] | None = None,
) -> TerrainLossResult:
    """Call Py1812.P1812.bt_loss with these inputs and package the result.

    Separate from terrain_loss so the reference tests can run the ITU's validation examples,
    which carry their own radio-climatic zones, through the same call. refractivity is the
    notes entry terrain_loss builds; without it, a dN or N0 equal to the reference value is
    reported as the reference and any other value as given by the caller.
    """
    p1812 = _p1812_module()
    problems = list(validity_problems or [])
    log = io.StringIO()
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):  # Py1812 prints its range warnings
        lb_db, _field_dbuv_per_m = p1812.bt_loss(
            inputs.f,
            inputs.p,
            np.array(inputs.d, dtype=float),
            np.array(inputs.h, dtype=float),
            np.array(inputs.R, dtype=float),
            np.array(inputs.zone, dtype=int),
            inputs.htg,
            inputs.hrg,
            inputs.pol,
            inputs.phi_t,
            inputs.phi_r,
            inputs.lam_t,
            inputs.lam_r,
            pL=inputs.pL,
            sigmaL=inputs.sigmaL,
            DN=inputs.DN,
            N0=inputs.N0,
            dct=inputs.dct,
            dcr=inputs.dcr,
            flag4=inputs.flag4,
            debug=1,
            fid_log=log,
        )
    messages = [line for line in printed.getvalue().splitlines() if line.strip()]
    for line in messages:
        logger.warning("Py1812: %s", line)

    notes: dict[str, Any] = {
        "implementation": f"Py1812 {_p1812_version()} (ITU-R P.1812-8)",
        "inputs": asdict(inputs),
        "reference_log": _parse_reference_log(log.getvalue()),
        "validity_problems": problems,
        "reference_messages": messages,
    }
    if refractivity is None:
        refractivity = _refractivity_note(
            inputs.DN,
            inputs.N0,
            lapse_given=inputs.DN != REFERENCE_DN,
            sea_level_given=inputs.N0 != REFERENCE_N0,
        )
    notes["refractivity"] = refractivity
    notes["refractivity_source"] = _refractivity_summary(refractivity)
    return TerrainLossResult(
        basic_loss_db=float(lb_db),
        model="p1812",
        in_validity_range=not problems,
        notes=notes,
    )


def _map_refractivity(name: str, value: float | None, reference: float, low: float, high: float) -> float:
    """The value to pass to Py1812: the reference where value is None, else value, checked against
    the range of the ITU maps (see MAP_REFRACTIVITY_LAPSE_MIN_N_UNITS_PER_KM)."""
    if value is None:
        return reference
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a number or None, got {value!r}")
    value = float(value)
    if not (low <= value <= high):
        raise ValueError(
            f"{name} = {value} is outside {low} to {high}, the range of the ITU-R P.1812-8 "
            "refractivity maps (DN50.txt and N050.txt, Annex 1 section 3.5). Site values come "
            "from those maps; check the site file."
        )
    return value


def _refractivity_note(dn: float, n0: float, lapse_given: bool, sea_level_given: bool) -> dict[str, Any]:
    """The notes entry recording the refractivity passed to Py1812 and where each value came from."""
    return {
        "refractivity_lapse_n_units_per_km": dn,
        "refractivity_lapse_source": _GIVEN_BY_CALLER if lapse_given else _REFERENCE_ATMOSPHERE,
        "sea_level_refractivity_n_units": n0,
        "sea_level_refractivity_source": _GIVEN_BY_CALLER if sea_level_given else _REFERENCE_ATMOSPHERE,
    }


def _refractivity_summary(refractivity: dict[str, Any]) -> str:
    """One line for notes["refractivity_source"]."""
    lapse = refractivity["refractivity_lapse_source"]
    sea_level = refractivity["sea_level_refractivity_source"]
    if lapse == sea_level:
        return lapse
    return f"dN {lapse}; N0 {sea_level}"


def _clutter_heights_m(profile: TerrainProfile) -> np.ndarray:
    """Representative clutter height R at each profile point, meters.

    A height in the profile is used as given (P.1812-8 Annex 1 section 3.2.1 prefers local values
    to its defaults). Where a point has a class but no height, the Table 2 default for that class
    is used (CLUTTER_TO_P1812). With neither, R is 0. P.1812 adds R only at intermediate points:
    the clutter at the tag and drone ends does not enter the loss (equation (1d)).
    """
    n = len(profile.distance_m)
    heights = np.zeros(n)
    if profile.clutter_class is not None:
        if len(profile.clutter_class) != n:
            raise ValueError(f"profile.clutter_class has length {len(profile.clutter_class)}, expected {n}")
        for i, name in enumerate(profile.clutter_class):
            if name not in CLUTTER_TO_P1812:
                raise ValueError(f"profile.clutter_class[{i}] = {name!r} is not one of {CLUTTER_CLASSES}")
            heights[i] = CLUTTER_TO_P1812[name][1]
    if profile.clutter_height_m is not None:
        given = np.asarray(profile.clutter_height_m, dtype=float)
        if given.shape != (n,):
            raise ValueError(f"profile.clutter_height_m has shape {given.shape}, expected ({n},)")
        if np.any(given[np.isfinite(given)] < 0):
            raise ValueError("profile.clutter_height_m must be zero or more")
        heights = np.where(np.isfinite(given), given, heights)
    return heights


def _parse_reference_log(text: str) -> dict[str, float]:
    """Turn Py1812's debug log ("name,equation,,value,") into {name: value}.

    A name that appears twice (Py1812 logs hst and hsr twice, from equations (85) and (90a)) gets
    its equation reference appended the second time.
    """
    values: dict[str, float] = {}
    for line in text.splitlines():
        fields = line.split(",")
        if len(fields) < 4 or not fields[0].strip() or fields[0].startswith("#"):
            continue
        name, reference = fields[0].strip(), fields[1].strip()
        try:
            value = float(fields[3])
        except ValueError:
            continue
        key = name if name not in values else f"{name} {reference}".strip()
        values[key] = value
    return values


@functools.cache
def _p1812_module():
    """Import Py1812.P1812, with or without the ITU's refractivity maps installed.

    Py1812 loads P1812.npz (built from the ITU's DN50.txt and N050.txt maps) when it is imported.
    The ITU forbids redistributing those maps, so a fresh install does not have the file and the
    import fails. Those maps are read only when bt_loss is called without DN and N0, and this
    module always passes both, so when the file is missing the import goes ahead with an empty
    map set. Results do not depend on whether the maps are installed.
    """
    try:
        return importlib.import_module("Py1812.P1812")
    except FileNotFoundError as exc:
        if "P1812.npz" not in str(exc):
            raise
    logger.info("Py1812 refractivity maps not installed; DN and N0 are always passed explicitly")
    real_load = np.load

    class _NoMaps:
        files: list[str] = []

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

    def _load(file, *args, **kwargs):
        if str(file).endswith("P1812.npz"):
            return _NoMaps()
        return real_load(file, *args, **kwargs)

    sys.modules.pop("Py1812.P1812", None)
    with mock.patch.object(np, "load", _load):
        return importlib.import_module("Py1812.P1812")


def _p1812_version() -> str:
    return getattr(importlib.import_module("Py1812"), "__version__", "unknown")
