"""Shared data types for the uavrt_sim model library.

Owned by the coordinator. Tasks read this file; they do not edit it. To change a type, write a
request under "For the coordinator" in its report (docs/reports/). The conventions behind every field are in docs/INTERFACES.md.

Naming rule: every numeric field and argument carries its unit as a suffix (_m, _deg, _db,
_dbi, _dbm, _dbm_per_hz, _hz, _s, _pct, _s_per_m). A name without a suffix is dimensionless.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

Polarization = Literal["vertical", "horizontal"]
AntennaMount = Literal["hanging", "body_fixed"]
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class GeoPoint:
    """A point on or above the earth.

    lat_deg, lon_deg: WGS84 geodetic latitude and longitude, degrees, east and north positive.
    amsl_m: height above mean sea level (the EGM2008 geoid, the datum of Copernicus GLO-30),
        meters. None when only the horizontal position is known.
    """

    lat_deg: float
    lon_deg: float
    amsl_m: float | None = None


@dataclass(frozen=True)
class Attitude:
    """Vehicle attitude in PX4's convention.

    Body frame is forward-right-down (FRD). Rotations are applied yaw, then pitch, then roll.
    yaw_deg is the heading of the body's forward axis, clockwise from true north.
    pitch_deg is positive nose up. roll_deg is positive right wing down.
    """

    roll_deg: float
    pitch_deg: float
    yaw_deg: float


@dataclass(frozen=True)
class GroundConstants:
    """Electrical properties of the ground, for the ground reflection.

    relative_permittivity: real part of the relative permittivity, dimensionless.
    conductivity_s_per_m: conductivity in siemens per meter.
    """

    relative_permittivity: float
    conductivity_s_per_m: float


@dataclass(frozen=True)
class ClutterSpec:
    """Ground cover near the ends of a path, as the terrain model needs it.

    clutter_class: one of the names in CLUTTER_CLASSES.
    height_m: representative clutter height above ground, meters.
    """

    clutter_class: str
    height_m: float


# Coarse classes that map onto ITU-R P.1812's and P.2108's categories. The terrain-model task
# owns the mapping from these names to each model's own inputs.
CLUTTER_CLASSES = ("open", "grass", "scrub", "forest", "suburban", "urban", "water")


@dataclass
class TerrainProfile:
    """Ground along the great-circle path between two points.

    Index 0 is the tag end. The last index is the drone end. All arrays have the same length.

    distance_m: distance from the tag end along the path, meters, starting at 0, increasing.
    ground_amsl_m: ground height above mean sea level at each point, meters.
    lat_deg, lon_deg: position of each point.
    clutter_class, clutter_height_m: per-point clutter, or None where the site gives none.
    elevation_source: per-point name of the elevation source used, or None if not recorded.
    """

    distance_m: FloatArray
    ground_amsl_m: FloatArray
    lat_deg: FloatArray
    lon_deg: FloatArray
    clutter_class: list[str] | None = None
    clutter_height_m: FloatArray | None = None
    elevation_source: list[str] | None = None

    def __post_init__(self) -> None:
        n = len(self.distance_m)
        for name in ("ground_amsl_m", "lat_deg", "lon_deg"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"TerrainProfile.{name} has length {len(getattr(self, name))}, expected {n}")
        if n < 2:
            raise ValueError("TerrainProfile needs at least two points")
        if np.any(np.diff(self.distance_m) <= 0):
            raise ValueError("TerrainProfile.distance_m must be strictly increasing")


@dataclass
class TwoRayResult:
    """Output of the two-ray model. Arrays broadcast to the shape of the inputs.

    transmission_loss_db: loss from an isotropic transmitter to the receiving antenna's
        terminals, positive, including whatever antenna amplitude gains were passed in. With no
        gains passed, this is the basic transmission loss between isotropic antennas.
    direct_length_m, reflected_length_m: lengths of the two rays.
    grazing_angle_deg: angle between the reflected ray and the ground at the reflection point.
    reflection_coefficient: complex reflection coefficient of the ground for that ray.
    """

    transmission_loss_db: FloatArray
    direct_length_m: FloatArray
    reflected_length_m: FloatArray
    grazing_angle_deg: FloatArray
    reflection_coefficient: NDArray[np.complex128]


@dataclass
class TerrainLossResult:
    """Output of the terrain model (ITU-R P.1812 or NTIA ITM) for one path.

    basic_loss_db: basic transmission loss between isotropic antennas, positive, at the
        requested location and time percentages.
    model: which model produced it, for example "p1812" or "itm".
    in_validity_range: False when any input is outside the range the model was validated for
        (distance, antenna heights, frequency). The value is still returned.
    notes: model-specific diagnostics (inputs as actually passed, warnings, sub-losses).
    """

    basic_loss_db: float
    model: str
    in_validity_range: bool
    notes: dict = field(default_factory=dict)


class AntennaPattern(Protocol):
    """Gain of an antenna as a function of direction, in the antenna's own frame.

    Antenna frame: +z runs along the antenna's main axis, from the feed point toward the tip of
    the element (for a hanging monopole, +z points down the whip). theta_deg is measured from
    +z (0 to 180). phi_deg is measured from the antenna's +x reference direction toward +y,
    right-handed (0 to 360).
    """

    def gain_dbi(self, theta_deg: ArrayLike, phi_deg: ArrayLike) -> FloatArray:
        """Power gain relative to isotropic, dBi, for each direction."""
        ...
