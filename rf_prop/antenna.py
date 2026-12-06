"""Antenna patterns and how antennas are mounted. Owned by task w1-4.
Stub: signatures are the contract.

Patterns are in the antenna's own frame (types.AntennaPattern). Mounting turns a direction in the
local ENU frame into (theta, phi) in that frame.
"""

from __future__ import annotations

from pathlib import Path

from numpy.typing import ArrayLike

from .types import AntennaMount, AntennaPattern, Attitude, FloatArray


def isotropic() -> AntennaPattern:
    """0 dBi in every direction."""
    raise NotImplementedError("task w1-4")


def half_wave_dipole() -> AntennaPattern:
    """Ideal lossless half-wave dipole along +z: peak 2.15 dBi broadside, nulls on the axis."""
    raise NotImplementedError("task w1-4")


def short_dipole() -> AntennaPattern:
    """Ideal lossless short dipole along +z: sin^2(theta) pattern, peak 1.76 dBi."""
    raise NotImplementedError("task w1-4")


def load_pattern_csv(path: Path) -> AntennaPattern:
    """A tabulated pattern from a CSV file in the format given in docs/INTERFACES.md.

    Interpolates between table points; phi wraps around at 360.
    """
    raise NotImplementedError("task w1-4")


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
    """
    raise NotImplementedError("task w1-4")


def gain_toward(
    pattern: AntennaPattern, axes_enu: FloatArray, direction_east: ArrayLike, direction_north: ArrayLike, direction_up: ArrayLike
) -> FloatArray:
    """Gain in dBi toward each direction, given in ENU (need not be unit length)."""
    raise NotImplementedError("task w1-4")
