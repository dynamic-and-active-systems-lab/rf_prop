"""Received power for one tag and one drone position. Owned by the coordinator; wave 2.
Stub: signature is the contract.

Combines the terrain profile, two-ray, the terrain model, the blend and the antennas into the
received signal power at the receiver's input. The map generator and both simulators call this.
"""

from __future__ import annotations

from dataclasses import dataclass

from .scenario import ScenarioSpec, TagSpec
from .types import Attitude, GeoPoint


@dataclass
class LinkResult:
    """Everything that went into one received-power value, for the truth log and the maps."""

    received_power_dbm: float
    ground_distance_m: float
    slant_range_m: float
    elevation_at_drone_deg: float
    rx_gain_direct_dbi: float
    near_loss_db: float
    far_loss_db: float
    far_in_validity_range: bool
    blend_weight: float
    blended_loss_db: float
    polarization_loss_db: float
    cable_loss_db: float


def received_power(scenario: ScenarioSpec, tag: TagSpec, drone: GeoPoint, attitude: Attitude) -> LinkResult:
    """Median received power (no shadowing or fading) at the receiver input, dBm."""
    raise NotImplementedError("coordinator, wave 2")
