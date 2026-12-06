"""Two-ray (direct plus ground-reflected) propagation over flat ground. Owned by task w1-2.
Stub: signatures are the contract.

Flat ground at the tag's ground height. Heights are above that ground. The ground is smooth and
uniform with the given electrical constants.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .types import FloatArray, GroundConstants, Polarization, TwoRayResult

# A receiving or transmitting antenna, seen by the two-ray model: given the elevation angle in
# degrees of a ray's direction as seen from that antenna (toward the other antenna for the
# direct ray, toward the reflection point for the reflected ray; negative below the antenna's
# horizontal), return the antenna's field amplitude gain relative to isotropic (the square root
# of its power gain, linear). See docs/INTERFACES.md section 5.
AmplitudeGain = Callable[[FloatArray], FloatArray]

GROUND_TYPES = ("sea_water", "fresh_water", "wet_ground", "medium_dry_ground", "very_dry_ground")


def ground_constants(ground_type: str, frequency_hz: float) -> GroundConstants:
    """Ground constants from ITU-R P.527 for one of GROUND_TYPES at a frequency."""
    raise NotImplementedError("task w1-2")


def reflection_coefficient(
    grazing_angle_deg: ArrayLike, frequency_hz: float, ground: GroundConstants, polarization: Polarization
) -> NDArray[np.complex128]:
    """Complex Fresnel reflection coefficient of the ground at each grazing angle."""
    raise NotImplementedError("task w1-2")


def two_ray(
    tx_height_agl_m: ArrayLike,
    rx_height_agl_m: ArrayLike,
    ground_distance_m: ArrayLike,
    frequency_hz: float,
    ground: GroundConstants,
    polarization: Polarization,
    tx_amplitude_gain: AmplitudeGain | None = None,
    rx_amplitude_gain: AmplitudeGain | None = None,
) -> TwoRayResult:
    """Two-ray transmission loss. Inputs broadcast against each other.

    tx is the tag and rx the drone antenna. With both gains left as None the antennas are
    isotropic and the result is the basic transmission loss.
    """
    raise NotImplementedError("task w1-2")
