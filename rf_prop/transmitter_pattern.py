"""The transmitter pattern: a smooth, random loss that depends on the direction from a transmitter
to the platform.

Owned by task rp3-1. The design is docs/INTERFACES.md section 15; this module implements it and
decides nothing of its own beyond the few points listed under "Choices" below. In short:

    pattern_db = - w(e) * sum over m = 1..M of  a_m * cos(m * (az - phi_m))

az is the azimuth from the transmitter toward the platform (degrees clockwise from true north),
e the platform's elevation above the transmitter's horizon (degrees), M the number of harmonics
(1 to 4), a_m >= 0 each harmonic's amplitude in dB and phi_m the direction of its strongest
signal. pattern_db is a loss (positive is weaker), so the transmitter is strongest toward phi_m.
There is no constant term, so the average over azimuth is 0 dB and the EIRP keeps its meaning as
the azimuth average. At most four harmonics keep the pattern smooth: its steepest change in
azimuth is at most sum m a_m dB per radian. The limit is physical: a radiator of radius a supports
about k a = 2 pi a / wavelength significant harmonics (R. F. Harrington, "Effect of antenna size on
gain, bandwidth, and efficiency," Journal of Research of the National Bureau of Standards 64D(1),
1960); the whip and what lies within a meter of it, at 1.7 to 2 m wavelengths, support two to four.

Elevation weight. w(e) is 1 inside the band [elevation_low_deg, elevation_high_deg] and falls to 0
outside it over taper_deg degrees as cos^2(90 deg * x), x the angle into the taper divided by
taper_deg (x = 1 at the taper's end), and is 0 beyond. Azimuth is undefined straight overhead, so
elevation_high_deg + taper_deg may not exceed 90 and the term is 0 there.

Random draw. Each transmitter draws from its own stream, rng.stream(seed, "tx_pattern/<id>"),
when the TransmitterPattern is built, so adding, removing or reordering transmitters changes no
other transmitter's pattern. It always takes the same draws, whatever its harmonics:
Generator.standard_normal((4, 2)), row m-1 giving c_m = x_m + j y_m (x in column 0, y in column 1).
The first M give amplitudes proportional to |c_m| and phi_m = arg(c_m) in degrees, taken as a
compass direction in [0, 360). All amplitudes are then scaled by one factor so the pattern's range
over azimuth, with w = 1, on the grid 0, 0.25, ..., 359.75 degrees, equals peak_to_peak_db. So
changing harmonics or peak_to_peak_db keeps a transmitter's directions. A transmitter with a
measured pattern uses it as given and draws nothing.

Choices this module makes where section 15 is silent (each listed in task rp3-1's report):

- taper_deg must be above 0 (a zero taper would put a step at the band's edge, and at 90 degrees
  when elevation_high_deg is 90), and the band is checked symmetrically below as above:
  elevation_low_deg - taper_deg may not be below -90, and elevation_low_deg may not exceed
  elevation_high_deg.
- A `measured` list may not be empty (use `enabled: false` for no pattern). Its
  strongest_azimuth_deg may be any finite number; it is used as given.
- With the section off, only unknown keys are rejected (in the section and in each transmitter's
  block); the values are not read, so a placeholder section does not stop a scenario loading, as
  with the fading section.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from . import rng
from .scenario import ScenarioError, ScenarioSpec
from .types import FloatArray

logger = logging.getLogger(__name__)

STREAM_PREFIX = "tx_pattern/"
MAX_HARMONICS = 4  # also the number of complex coefficients every drawn transmitter takes
GRID_STEP_DEG = 0.25  # the azimuth grid on which the drawn pattern's peak-to-peak is set

DEFAULT_HARMONICS = 2
DEFAULT_ELEVATION_LOW_DEG = 0.0
DEFAULT_ELEVATION_HIGH_DEG = 80.0
DEFAULT_TAPER_DEG = 10.0

SECTION_KEYS = ("enabled", "peak_to_peak_db", "harmonics", "elevation_low_deg", "elevation_high_deg", "taper_deg")
TRANSMITTER_KEYS = SECTION_KEYS + ("measured",)
MEASURED_KEYS = ("order", "amplitude_db", "strongest_azimuth_deg")

_GRID_DEG = np.arange(int(round(360.0 / GRID_STEP_DEG)), dtype=np.float64) * GRID_STEP_DEG


@dataclass(frozen=True)
class TransmitterPatternSettings:
    """One transmitter's pattern, with the section's values and its own overrides resolved.

    harmonics: (order, amplitude_db, strongest_azimuth_deg) for each harmonic in use, by order;
    () when the pattern is off for this transmitter. measured: True when they came from the
    transmitter's `measured` list rather than a draw.
    """

    enabled: bool
    harmonics: tuple[tuple[int, float, float], ...] = ()
    elevation_low_deg: float = DEFAULT_ELEVATION_LOW_DEG
    elevation_high_deg: float = DEFAULT_ELEVATION_HIGH_DEG
    taper_deg: float = DEFAULT_TAPER_DEG
    measured: bool = False


class TransmitterPattern:
    """Every transmitter's direction pattern for one scenario, drawn or read at construction.

    After construction the pattern is a plain function of direction: pattern_db gives the loss
    in dB (positive is weaker) to add to the link loss after the blend, with shadowing and fading
    (docs/INTERFACES.md sections 3 and 15).
    """

    def __init__(self, scenario: ScenarioSpec):
        where = f"{scenario.path}: transmitter_pattern"
        section = getattr(scenario, "transmitter_pattern", None)
        if section is None:
            section = {}
        _check_mapping(section, where, SECTION_KEYS)
        self._ids = tuple(t.id for t in scenario.transmitters)
        if len(set(self._ids)) != len(self._ids):
            raise ValueError(f"scenario transmitter ids must be unique, got {list(self._ids)}")
        enabled = section.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ScenarioError(f"{where}.enabled: must be true or false, got {enabled!r}")
        self._enabled = enabled
        blocks = {}
        for i, tx in enumerate(scenario.transmitters):
            block = getattr(tx, "pattern", None)
            tw = f"{scenario.path}: transmitters[{i}] (id {tx.id!r}).pattern"
            if block is not None:
                _check_mapping(block, tw, TRANSMITTER_KEYS)
            blocks[tx.id] = (block or {}, tw)
        self._settings: dict[str, TransmitterPatternSettings] = {}
        if not enabled:
            for tid in self._ids:
                self._settings[tid] = TransmitterPatternSettings(enabled=False)
            return
        base = _read_values(section, where)
        _check_band(_merged(base, {}), where)
        for tx in scenario.transmitters:
            block, tw = blocks[tx.id]
            self._settings[tx.id] = _resolve(scenario.seed, tx.id, base, block, tw)

    @property
    def enabled(self) -> bool:
        """The scenario's `transmitter_pattern.enabled`: the one switch for every transmitter."""
        return self._enabled

    def settings(self, transmitter_id: str) -> TransmitterPatternSettings:
        """The resolved settings of one transmitter's pattern."""
        self._check_id(transmitter_id)
        return self._settings[transmitter_id]

    def harmonics(self, transmitter_id: str) -> list[tuple[int, float, float]]:
        """(order, amplitude_db, strongest_azimuth_deg) per harmonic, by order; [] when off."""
        return list(self.settings(transmitter_id).harmonics)

    def pattern_db(self, transmitter_id: str, azimuth_deg: ArrayLike, elevation_deg: ArrayLike) -> FloatArray:
        """The pattern's loss, dB (positive is weaker), toward the given direction(s).

        azimuth_deg: from the transmitter toward the platform, clockwise from true north.
        elevation_deg: the platform's elevation above the transmitter's horizon, -90 to 90.
        Arguments broadcast; returns float64 of the broadcast shape (0-dimensional for scalars),
        zeros when the pattern is off for this transmitter.
        """
        s = self.settings(transmitter_id)
        az = np.asarray(azimuth_deg, dtype=np.float64)
        el = np.asarray(elevation_deg, dtype=np.float64)
        shape = np.broadcast_shapes(az.shape, el.shape)
        if np.any(np.abs(el) > 90.0):
            raise ValueError("elevation_deg must be between -90 and 90 degrees")
        if not s.harmonics:
            return np.zeros(shape, dtype=np.float64)
        w = elevation_weight(el, s.elevation_low_deg, s.elevation_high_deg, s.taper_deg)
        # + 0.0 turns the -0.0 that a zero weight gives into 0.0, so 0 dB prints as 0.00.
        return np.asarray(-w * azimuth_sum_db(s.harmonics, az) + 0.0, dtype=np.float64).reshape(shape)

    def _check_id(self, transmitter_id: str) -> None:
        if transmitter_id not in self._settings:
            raise ValueError(f"transmitter_id {transmitter_id!r} is not in the scenario; it has {list(self._ids)}")


def azimuth_sum_db(harmonics, azimuth_deg: ArrayLike) -> FloatArray:
    """sum over the harmonics of a_m cos(m (az - phi_m)), dB: the pattern's gain with w = 1.

    harmonics: (order, amplitude_db, strongest_azimuth_deg) tuples. The pattern's loss is minus
    this times the elevation weight.
    """
    az = np.asarray(azimuth_deg, dtype=np.float64)
    out = np.zeros(az.shape, dtype=np.float64)
    for m, a_db, phi_deg in harmonics:
        out = out + a_db * np.cos(m * np.radians(az - phi_deg))
    return out


def elevation_weight(elevation_deg: ArrayLike, low_deg: float, high_deg: float, taper_deg: float) -> FloatArray:
    """w(e): 1 inside [low_deg, high_deg], cos^2(90 deg * x) over the taper, 0 beyond.

    x is the angle into the taper divided by taper_deg; x = 1 (and beyond) gives exactly 0.
    """
    e = np.asarray(elevation_deg, dtype=np.float64)
    into = np.maximum(np.maximum(e - high_deg, low_deg - e), 0.0) / taper_deg
    w = np.cos(0.5 * math.pi * np.minimum(into, 1.0)) ** 2
    return np.where(into >= 1.0, 0.0, np.where(into <= 0.0, 1.0, w))


def draw_coefficients(seed: int, transmitter_id: str) -> np.ndarray:
    """The four complex coefficients c_m one transmitter draws from its own stream, m = 1..4."""
    z = rng.stream(seed, STREAM_PREFIX + str(transmitter_id)).standard_normal((MAX_HARMONICS, 2))
    return z[:, 0] + 1j * z[:, 1]


def scaled_harmonics(coefficients: np.ndarray, harmonics: int, peak_to_peak_db: float) -> tuple[tuple[int, float, float], ...]:
    """The first `harmonics` coefficients as (order, amplitude_db, strongest_azimuth_deg), scaled so
    the pattern's range over the 0.25-degree azimuth grid is exactly peak_to_peak_db."""
    c = np.asarray(coefficients)[:harmonics]
    amp = np.abs(c)
    phi = np.mod(np.degrees(np.angle(c)), 360.0)
    phi = np.where(phi >= 360.0, 0.0, phi)
    raw = tuple((m + 1, float(amp[m]), float(phi[m])) for m in range(harmonics))
    g = azimuth_sum_db(raw, _GRID_DEG)
    span = float(g.max() - g.min())
    factor = peak_to_peak_db / span if span > 0.0 else 0.0
    return tuple((m, a * factor, p) for m, a, p in raw)


# --- reading the scenario ---------------------------------------------------------------------


def _check_mapping(d, where: str, allowed: tuple[str, ...]) -> None:
    if not isinstance(d, dict):
        raise ScenarioError(f"{where}: expected a mapping, got {type(d).__name__}")
    unknown = set(d) - set(allowed)
    if unknown:
        raise ScenarioError(f"{where}: unknown key(s) {sorted(unknown)}; allowed: {sorted(allowed)}")


def _number(d: dict, key: str, where: str) -> float:
    v = d[key]
    if isinstance(v, str):  # PyYAML reads some exponent notation as a string, as scenario.py notes
        try:
            v = float(v)
        except ValueError:
            pass
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ScenarioError(f"{where}.{key}: expected a finite number, got {v!r}")
    return float(v)


def _read_values(d: dict, where: str) -> dict:
    """The section's or a transmitter's numeric keys, each checked on its own; absent keys are left out."""
    out: dict = {}
    if "peak_to_peak_db" in d:
        out["peak_to_peak_db"] = _number(d, "peak_to_peak_db", where)
        if out["peak_to_peak_db"] < 0.0:
            raise ScenarioError(f"{where}.peak_to_peak_db: must be >= 0, got {d['peak_to_peak_db']!r}")
    if "harmonics" in d:
        m = d["harmonics"]
        if isinstance(m, bool) or not isinstance(m, int) or not 1 <= m <= MAX_HARMONICS:
            raise ScenarioError(f"{where}.harmonics: must be a whole number from 1 to {MAX_HARMONICS}, got {m!r}")
        out["harmonics"] = int(m)
    for k in ("elevation_low_deg", "elevation_high_deg", "taper_deg"):
        if k in d:
            out[k] = _number(d, k, where)
    return out


def _merged(base: dict, own: dict) -> dict:
    out = {"harmonics": DEFAULT_HARMONICS, "elevation_low_deg": DEFAULT_ELEVATION_LOW_DEG,
           "elevation_high_deg": DEFAULT_ELEVATION_HIGH_DEG, "taper_deg": DEFAULT_TAPER_DEG}
    out.update(base)
    out.update(own)
    return out


def _check_band(v: dict, where: str) -> None:
    lo, hi, taper = v["elevation_low_deg"], v["elevation_high_deg"], v["taper_deg"]
    if not taper > 0.0:
        raise ScenarioError(f"{where}.taper_deg: must be > 0, got {taper!r}")
    if not lo <= hi:
        raise ScenarioError(f"{where}: elevation_low_deg ({lo!r}) may not exceed elevation_high_deg ({hi!r})")
    if hi + taper > 90.0:
        raise ScenarioError(f"{where}: elevation_high_deg + taper_deg ({hi!r} + {taper!r}) may not exceed 90")
    if lo - taper < -90.0:
        raise ScenarioError(f"{where}: elevation_low_deg - taper_deg ({lo!r} - {taper!r}) may not be below -90")


def _measured(v, where: str) -> tuple[tuple[int, float, float], ...]:
    if not isinstance(v, list) or not v:
        raise ScenarioError(f"{where}: must be a non-empty list of {{order, amplitude_db, strongest_azimuth_deg}}")
    out = []
    for i, h in enumerate(v):
        hw = f"{where}[{i}]"
        _check_mapping(h, hw, MEASURED_KEYS)
        missing = [k for k in MEASURED_KEYS if k not in h]
        if missing:
            raise ScenarioError(f"{hw}: missing key(s) {missing}")
        m = h["order"]
        if isinstance(m, bool) or not isinstance(m, int) or not 1 <= m <= MAX_HARMONICS:
            raise ScenarioError(f"{hw}.order: must be a whole number from 1 to {MAX_HARMONICS}, got {m!r}")
        a = _number(h, "amplitude_db", hw)
        if a < 0.0:
            raise ScenarioError(f"{hw}.amplitude_db: must be >= 0, got {h['amplitude_db']!r}")
        out.append((int(m), a, _number(h, "strongest_azimuth_deg", hw)))
    orders = [m for m, _, _ in out]
    if len(set(orders)) != len(orders):
        raise ScenarioError(f"{where}: each order may appear at most once, got orders {orders}")
    return tuple(sorted(out))


def _resolve(seed: int, tid: str, base: dict, block: dict, where: str) -> TransmitterPatternSettings:
    """One transmitter's settings, with the section enabled: its block's values over the section's."""
    on = block.get("enabled", True)
    if not isinstance(on, bool):
        raise ScenarioError(f"{where}.enabled: must be true or false, got {on!r}")
    if not on:
        return TransmitterPatternSettings(enabled=False)
    v = _merged(base, _read_values(block, where))
    _check_band(v, where)
    band = dict(elevation_low_deg=v["elevation_low_deg"], elevation_high_deg=v["elevation_high_deg"],
                taper_deg=v["taper_deg"])
    if "measured" in block:
        return TransmitterPatternSettings(True, _measured(block["measured"], f"{where}.measured"), measured=True, **band)
    if "peak_to_peak_db" not in v:
        raise ScenarioError(
            f"{where}: transmitter {tid!r} has the pattern on but no peak_to_peak_db (in its own pattern block "
            "or the transmitter_pattern section) and no measured list"
        )
    harmonics = scaled_harmonics(draw_coefficients(seed, tid), v["harmonics"], v["peak_to_peak_db"])
    return TransmitterPatternSettings(True, harmonics, **band)
