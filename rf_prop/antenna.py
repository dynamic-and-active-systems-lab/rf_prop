"""Antenna patterns and how antennas are mounted. Owned by task w1-4.

Patterns are in the antenna's own frame (types.AntennaPattern). Mounting turns a direction in the
local ENU frame into (theta, phi) in that frame.

Conventions (docs/INTERFACES.md section 2): +z runs along the element from the feed toward the
tip, theta is measured from +z, phi from +x toward +y. Every pattern here is lossless, so its
power gain equals its directivity and integrates to 4 pi steradians over the sphere.

A gain of exactly zero (the axis nulls of the closed-form dipoles) is returned as -inf dBi rather
than being replaced by a floor value. Callers that turn gain into amplitude, 10**(g/20), get 0.
"""

from __future__ import annotations

import csv
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from .types import AntennaMount, AntennaPattern, Attitude, FloatArray

log = logging.getLogger(__name__)

# Two grid coordinates closer than this are the same grid line, degrees. Pattern files are
# written with a few decimals at most, so this only absorbs floating-point noise.
_GRID_TOLERANCE_DEG = 1e-6


def _check_angles(theta_deg: ArrayLike, phi_deg: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Broadcast theta and phi to float64 arrays; theta must lie in [0, 180] degrees."""
    theta, phi = np.broadcast_arrays(np.asarray(theta_deg, dtype=np.float64), np.asarray(phi_deg, dtype=np.float64))
    if not np.all((theta >= 0.0) & (theta <= 180.0)):
        raise ValueError("theta_deg must be between 0 and 180 degrees (and not NaN)")
    if not np.all(np.isfinite(phi)):
        raise ValueError("phi_deg must be finite")
    return theta, phi


def _linear_to_dbi(gain_linear: FloatArray) -> FloatArray:
    """10 log10 of a linear power gain, with an exact zero giving -inf dBi and no warning."""
    with np.errstate(divide="ignore"):
        return np.asarray(10.0 * np.log10(gain_linear), dtype=np.float64)


# ---------------------------------------------------------------------------------------------
# Closed-form patterns
# ---------------------------------------------------------------------------------------------


def _cin(x: float) -> float:
    """The modified cosine integral Cin(x) = integral from 0 to x of (1 - cos t) / t dt.

    Abramowitz and Stegun, Handbook of Mathematical Functions (1964), 5.2.2 defines
    Cin(x) = gamma + ln x - Ci(x), and the series for Ci in 5.2.16 then gives
    Cin(x) = -sum_{k>=1} (-x^2)^k / (2k (2k)!). The terms alternate and fall off factorially, so
    60 terms is far more than double precision needs for x = 2 pi.
    """
    total = 0.0
    for k in range(1, 61):
        total -= (-(x * x)) ** k / (2 * k * math.factorial(2 * k))
    return total


# Peak directivity of a thin half-wave dipole with a sinusoidal current, D0 = 4 / Cin(2 pi)
# = 1.6409, or 2.15 dBi. Balanis, Antenna Theory: Analysis and Design, 4th ed. (Wiley, 2016),
# section 4.6, half-wavelength dipole (radiation intensity, radiated power and directivity).
_HALF_WAVE_PEAK_LINEAR = 4.0 / _cin(2.0 * math.pi)


@dataclass(frozen=True)
class IsotropicPattern:
    """0 dBi in every direction."""

    def gain_dbi(self, theta_deg: ArrayLike, phi_deg: ArrayLike) -> FloatArray:
        theta, _ = _check_angles(theta_deg, phi_deg)
        return np.zeros(theta.shape, dtype=np.float64)


@dataclass(frozen=True)
class ShortDipolePattern:
    """Ideal lossless short (infinitesimal) dipole along +z.

    G(theta) = 1.5 sin^2(theta): Balanis, Antenna Theory: Analysis and Design, 4th ed.
    (Wiley, 2016), section 4.2 (infinitesimal dipole; radiation intensity proportional to
    sin^2 theta, maximum directivity 3/2). The same 3/2 holds for any dipole much shorter than a
    wavelength (Balanis section 4.3).
    """

    def gain_dbi(self, theta_deg: ArrayLike, phi_deg: ArrayLike) -> FloatArray:
        theta, _ = _check_angles(theta_deg, phi_deg)
        s = np.sin(np.radians(theta))
        # sin(180 deg) is 1.2e-16 in floating point, not 0; the axis nulls are set exactly.
        s = np.where((theta == 0.0) | (theta == 180.0), 0.0, s)
        return _linear_to_dbi(1.5 * s * s)


@dataclass(frozen=True)
class HalfWaveDipolePattern:
    """Ideal lossless thin half-wave dipole along +z, sinusoidal current.

    G(theta) = (4 / Cin(2 pi)) [cos((pi/2) cos theta) / sin theta]^2: Balanis, Antenna Theory:
    Analysis and Design, 4th ed. (Wiley, 2016), section 4.6. The bracket is the far-field shape
    of the half-wave dipole; 4 / Cin(2 pi) = 1.6409 is its directivity. The pattern is zero on
    the axis (theta = 0 and 180 degrees), where the bracket's limit is 0.
    """

    def gain_dbi(self, theta_deg: ArrayLike, phi_deg: ArrayLike) -> FloatArray:
        theta, _ = _check_angles(theta_deg, phi_deg)
        t = np.radians(theta)
        on_axis = (theta == 0.0) | (theta == 180.0)
        s = np.where(on_axis, 1.0, np.sin(t))  # avoids 0/0 on the axis; replaced below
        shape = np.where(on_axis, 0.0, np.cos(0.5 * np.pi * np.cos(t)) / s)
        return _linear_to_dbi(_HALF_WAVE_PEAK_LINEAR * shape * shape)


def isotropic() -> AntennaPattern:
    """0 dBi in every direction."""
    return IsotropicPattern()


def half_wave_dipole() -> AntennaPattern:
    """Ideal lossless half-wave dipole along +z: peak 2.15 dBi broadside, nulls on the axis."""
    return HalfWaveDipolePattern()


def short_dipole() -> AntennaPattern:
    """Ideal lossless short dipole along +z: sin^2(theta) pattern, peak 1.76 dBi."""
    return ShortDipolePattern()


# ---------------------------------------------------------------------------------------------
# Tabulated patterns
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TabulatedPattern:
    """A pattern read from a CSV file (docs/INTERFACES.md section 7).

    frequency_hz, source: the file's required metadata.
    theta_step_deg, phi_step_deg: grid spacing. Theta runs 0 to 180 inclusive, phi 0 up to 360.
    gain_table_dbi: gain on the grid, shape (number of theta values, number of phi values).

    Interpolation is bilinear in theta and phi on the linear power gain, 10**(gain_dbi/10), with
    phi wrapping at 360. Linear power rather than dB because a table may hold exact or very deep
    nulls (-inf, or a large negative number from NEC): in dB one such point drags its whole grid
    cell toward -inf, while in linear power it only pulls the cell toward zero. The interpolated
    power also never exceeds the largest of the four surrounding grid values. Away from nulls the
    two choices differ by hundredths of a dB. The cost is that a null between grid points is
    filled in somewhat; tests/test_antenna.py measures how much on a 5-degree grid.
    """

    frequency_hz: float
    source: str
    theta_step_deg: float
    phi_step_deg: float
    gain_table_dbi: FloatArray

    def gain_dbi(self, theta_deg: ArrayLike, phi_deg: ArrayLike) -> FloatArray:
        theta, phi = _check_angles(theta_deg, phi_deg)
        power = 10.0 ** (self.gain_table_dbi / 10.0)
        n_theta, n_phi = power.shape

        u = theta / self.theta_step_deg
        i0 = np.clip(np.floor(u).astype(np.int64), 0, n_theta - 2)
        fu = u - i0  # 0 to 1 within the cell; theta = 180 lands at fu = 1 in the last cell

        v = np.mod(phi, 360.0) / self.phi_step_deg
        j0 = np.floor(v).astype(np.int64) % n_phi
        fv = v - np.floor(v)
        j1 = (j0 + 1) % n_phi  # wrap: the cell after the last phi is phi = 0 again

        p = (
            (1 - fu) * (1 - fv) * power[i0, j0]
            + (1 - fu) * fv * power[i0, j1]
            + fu * (1 - fv) * power[i0 + 1, j0]
            + fu * fv * power[i0 + 1, j1]
        )
        return _linear_to_dbi(np.asarray(p, dtype=np.float64))


def _even_grid(values: FloatArray, name: str, path: Path) -> float:
    """Step of an evenly spaced, sorted set of distinct grid values; ValueError if uneven."""
    if len(values) < 2:
        raise ValueError(f"{path}: {name} needs at least two distinct values, found {len(values)}")
    steps = np.diff(values)
    step = float(steps[0])
    if np.any(np.abs(steps - step) > _GRID_TOLERANCE_DEG):
        raise ValueError(f"{path}: {name} values are not evenly spaced (steps from {steps.min()} to {steps.max()} deg)")
    return step


def _distinct(values: FloatArray) -> FloatArray:
    """Sorted distinct values, merging any closer together than the grid tolerance."""
    v = np.sort(values)
    keep = np.concatenate(([True], np.diff(v) > _GRID_TOLERANCE_DEG))
    return v[keep]


def load_pattern_csv(path: Path) -> AntennaPattern:
    """A tabulated pattern from a CSV file in the format given in docs/INTERFACES.md.

    Interpolates between table points; phi wraps around at 360. Interpolation is bilinear in
    linear power (see TabulatedPattern for why). A gain of -inf dBi is accepted as an exact null;
    NaN and +inf are rejected. Raises ValueError, naming the file, if the metadata lines
    frequency_hz or source are missing, or if the grid is incomplete, unevenly spaced, has a
    point twice, or does not span theta 0 to 180 and phi 0 to 360 minus one step.
    """
    path = Path(path)
    metadata: dict[str, str] = {}
    header: list[str] | None = None
    rows: list[tuple[float, float, float]] = []

    with path.open(newline="") as f:
        for line_number, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                # "# key: value" is metadata; any other comment line is ignored.
                key, sep, value = stripped[1:].partition(":")
                if sep and key.strip() and " " not in key.strip():
                    metadata[key.strip()] = value.strip()
                continue
            fields = [x.strip() for x in next(csv.reader([stripped]))]
            if header is None:
                header = fields
                if header != ["theta_deg", "phi_deg", "gain_dbi"]:
                    raise ValueError(f"{path}:{line_number}: header must be theta_deg,phi_deg,gain_dbi, found {stripped!r}")
                continue
            if len(fields) != 3:
                raise ValueError(f"{path}:{line_number}: expected 3 values, found {len(fields)}")
            try:
                theta, phi, gain = (float(x) for x in fields)
            except ValueError as e:
                raise ValueError(f"{path}:{line_number}: {e}") from None
            rows.append((theta, phi, gain))

    for key in ("frequency_hz", "source"):
        if not metadata.get(key):
            raise ValueError(f"{path}: required metadata line '# {key}: ...' is missing or empty")
    try:
        frequency_hz = float(metadata["frequency_hz"])
    except ValueError:
        raise ValueError(f"{path}: frequency_hz is not a number: {metadata['frequency_hz']!r}") from None
    if not (math.isfinite(frequency_hz) and frequency_hz > 0):
        raise ValueError(f"{path}: frequency_hz must be positive, found {frequency_hz}")
    if header is None or not rows:
        raise ValueError(f"{path}: no header row or no data rows")

    table = np.array(rows, dtype=np.float64)
    theta_col, phi_col, gain_col = table[:, 0], table[:, 1], table[:, 2]
    if np.any(np.isnan(gain_col)) or np.any(gain_col == np.inf):
        raise ValueError(f"{path}: gain_dbi must be a number or -inf (an exact null), not NaN or +inf")
    if not (np.all(np.isfinite(theta_col)) and np.all(np.isfinite(phi_col))):
        raise ValueError(f"{path}: theta_deg and phi_deg must be finite")

    thetas = _distinct(theta_col)
    phis = _distinct(phi_col)
    theta_step = _even_grid(thetas, "theta_deg", path)
    phi_step = _even_grid(phis, "phi_deg", path)
    if abs(thetas[0]) > _GRID_TOLERANCE_DEG or abs(thetas[-1] - 180.0) > _GRID_TOLERANCE_DEG:
        raise ValueError(f"{path}: theta_deg must run from 0 to 180 inclusive, found {thetas[0]} to {thetas[-1]}")
    if abs(phis[0]) > _GRID_TOLERANCE_DEG or abs(phis[-1] + phi_step - 360.0) > _GRID_TOLERANCE_DEG:
        raise ValueError(
            f"{path}: phi_deg must run from 0 up to but not including 360 in even steps, "
            f"found {phis[0]} to {phis[-1]} in steps of {phi_step}"
        )

    i = np.rint(theta_col / theta_step).astype(np.int64)
    j = np.rint(phi_col / phi_step).astype(np.int64)
    n_theta, n_phi = len(thetas), len(phis)
    counts = np.zeros((n_theta, n_phi), dtype=np.int64)
    np.add.at(counts, (i, j), 1)
    if np.any(counts > 1):
        raise ValueError(f"{path}: {int((counts > 1).sum())} theta/phi grid points appear more than once")
    if np.any(counts == 0):
        raise ValueError(f"{path}: grid incomplete, {int((counts == 0).sum())} of {n_theta * n_phi} theta/phi points missing")

    gain = np.empty((n_theta, n_phi), dtype=np.float64)
    gain[i, j] = gain_col
    log.debug("loaded %s: %d x %d grid, %g Hz", path, n_theta, n_phi, frequency_hz)
    return TabulatedPattern(
        frequency_hz=frequency_hz,
        source=metadata["source"],
        theta_step_deg=theta_step,
        phi_step_deg=phi_step,
        gain_table_dbi=gain,
    )


# ---------------------------------------------------------------------------------------------
# Mounting geometry
# ---------------------------------------------------------------------------------------------

# NED (north-east-down, the frame PX4's attitude is defined in) to ENU: east = NED y,
# north = NED x, up = -NED z.
_ENU_FROM_NED = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def _ned_from_body(attitude: Attitude) -> FloatArray:
    """Rotation taking body FRD (forward-right-down) vectors to NED.

    R = Rz(yaw) Ry(pitch) Rx(roll): the yaw-then-pitch-then-roll (Z-Y-X, or 3-2-1) Euler
    sequence of PX4's attitude convention (docs/INTERFACES.md section 2), with the elementary
    right-handed rotations about the NED axes. This is the transpose of the standard 3-2-1
    direction cosine matrix from the navigation frame to the body frame in Stevens, Lewis and
    Johnson, Aircraft Control and Simulation, 3rd ed. (Wiley, 2016), chapter 1. With these signs,
    positive pitch raises the nose, positive roll lowers the right wing and positive yaw turns
    the nose clockwise seen from above; tests/test_antenna.py checks each.
    """
    r, p, y = (math.radians(a) for a in (attitude.roll_deg, attitude.pitch_deg, attitude.yaw_deg))
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return rz @ ry @ rx


def _rotation_about(axis: FloatArray, angle_rad: float) -> FloatArray:
    """Right-handed rotation by angle_rad about a unit axis (Rodrigues' rotation formula).

    R = I + sin(a) K + (1 - cos(a)) K^2, with K the cross-product matrix of the axis: Goldstein,
    Poole and Safko, Classical Mechanics, 3rd ed. (Addison-Wesley, 2002), chapter 4, the rotation
    formula for a finite rotation about a fixed axis.
    """
    kx, ky, kz = axis
    k = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]])
    return np.eye(3) + math.sin(angle_rad) * k + (1.0 - math.cos(angle_rad)) * (k @ k)


def antenna_axes_enu(
    mount: AntennaMount,
    attitude: Attitude,
    swing_tilt_deg: float = 0.0,
    swing_azimuth_deg: float = 0.0,
) -> FloatArray:
    """3x3 matrix whose columns are the antenna frame's x, y, z axes expressed in ENU.

    "hanging": the element hangs below the drone; +z points straight down in ENU, tilted by
    swing_tilt_deg away from vertical toward swing_azimuth_deg (clockwise from north). Its +x
    reference is the drone's forward direction projected onto the horizontal. The drone's roll
    and pitch do not tilt a hanging antenna.
    "body_fixed": the antenna frame is fixed to the body (for a rigidly mounted antenna); +z is
    body down and +x is body forward, rotated by the full attitude. Swing arguments must be 0.

    Hanging, unswung: x = (sin yaw, cos yaw, 0), z = (0, 0, -1), y = z cross x, which is the
    drone's right side, horizontal. So phi is the azimuth of a direction measured clockwise from
    the drone's nose, seen from above. Swing then rotates that whole frame by the smallest
    rotation taking straight down to the tilted direction: swing_tilt_deg about the horizontal
    axis at right angles to swing_azimuth_deg. The contract fixes only where +z points under
    swing; how x follows it is this module's choice. swing_tilt_deg must be 0 to 90 (a hanging
    element cannot rise above the drone).
    """
    for name, value in (
        ("attitude.roll_deg", attitude.roll_deg),
        ("attitude.pitch_deg", attitude.pitch_deg),
        ("attitude.yaw_deg", attitude.yaw_deg),
        ("swing_tilt_deg", swing_tilt_deg),
        ("swing_azimuth_deg", swing_azimuth_deg),
    ):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value}")

    if mount == "body_fixed":
        if swing_tilt_deg != 0.0 or swing_azimuth_deg != 0.0:
            raise ValueError("swing_tilt_deg and swing_azimuth_deg must be 0 for a body_fixed antenna")
        # Antenna x, y, z are body forward, right, down: z cross x = down cross forward = right,
        # so the antenna frame is the body frame itself.
        return _ENU_FROM_NED @ _ned_from_body(attitude)

    if mount != "hanging":
        raise ValueError(f"mount must be 'hanging' or 'body_fixed', got {mount!r}")
    if not 0.0 <= swing_tilt_deg <= 90.0:
        raise ValueError(f"swing_tilt_deg must be between 0 and 90 degrees for a hanging antenna, got {swing_tilt_deg}")

    yaw = math.radians(attitude.yaw_deg)
    x = np.array([math.sin(yaw), math.cos(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    axes = np.column_stack([x, y, z])
    if swing_tilt_deg == 0.0:
        return axes

    az = math.radians(swing_azimuth_deg)
    toward = np.array([math.sin(az), math.cos(az), 0.0])  # horizontal unit vector at the azimuth
    # Turning straight down toward `toward` is a right-handed rotation about (down cross toward).
    return _rotation_about(np.cross(z, toward), math.radians(swing_tilt_deg)) @ axes


def gain_toward(
    pattern: AntennaPattern, axes_enu: FloatArray, direction_east: ArrayLike, direction_north: ArrayLike, direction_up: ArrayLike
) -> FloatArray:
    """Gain in dBi toward each direction, given in ENU (need not be unit length).

    theta is the angle between the direction and the antenna's +z axis (the third column of
    axes_enu); phi is the direction's angle from +x toward +y after projection onto the
    antenna's x-y plane. Directions broadcast against each other. A zero-length direction raises
    ValueError.
    """
    axes = np.asarray(axes_enu, dtype=np.float64)
    if axes.shape != (3, 3):
        raise ValueError(f"axes_enu must be a 3x3 matrix, got shape {axes.shape}")
    e, n, u = np.broadcast_arrays(
        np.asarray(direction_east, dtype=np.float64),
        np.asarray(direction_north, dtype=np.float64),
        np.asarray(direction_up, dtype=np.float64),
    )
    if not (np.all(np.isfinite(e)) and np.all(np.isfinite(n)) and np.all(np.isfinite(u))):
        raise ValueError("direction_east, direction_north and direction_up must be finite")
    length = np.sqrt(e * e + n * n + u * u)
    if np.any(length == 0.0):
        raise ValueError("direction (direction_east, direction_north, direction_up) must not be zero length")

    # Components along the antenna axes: the columns of axes_enu are those axes in ENU.
    cx = axes[0, 0] * e + axes[1, 0] * n + axes[2, 0] * u
    cy = axes[0, 1] * e + axes[1, 1] * n + axes[2, 1] * u
    cz = axes[0, 2] * e + axes[1, 2] * n + axes[2, 2] * u
    # Clipping only absorbs rounding: cz / length can come out a few ulp beyond +-1.
    theta_deg = np.degrees(np.arccos(np.clip(cz / length, -1.0, 1.0)))
    phi_deg = np.mod(np.degrees(np.arctan2(cy, cx)), 360.0)
    phi_deg = np.where(phi_deg >= 360.0, 0.0, phi_deg)  # mod of a tiny negative angle rounds to 360
    return np.asarray(pattern.gain_dbi(theta_deg, phi_deg), dtype=np.float64)
