"""Terrain-specific path loss from an established model. Owned by task w1-3.
Stub: signatures are the contract.

Wraps a reference implementation of ITU-R P.1812 (default) or NTIA's ITM. Never a new model.
"""

from __future__ import annotations

from typing import Literal

from .types import Polarization, TerrainLossResult, TerrainProfile

TerrainModelName = Literal["p1812", "itm"]


def terrain_loss(
    profile: TerrainProfile,
    frequency_hz: float,
    tx_height_agl_m: float,
    rx_height_agl_m: float,
    polarization: Polarization,
    location_pct: float = 50.0,
    time_pct: float = 50.0,
    model: TerrainModelName = "p1812",
) -> TerrainLossResult:
    """Basic transmission loss over one terrain profile, between isotropic antennas.

    tx is the tag, at index 0 of the profile; rx is the drone, at the last index. Heights are
    above the ground at each end. Call with location_pct=50 so the model's own location
    variability is not added on top of the simulator's shadowing (DESIGN.md section 8).
    Inputs outside the model's validated range are still evaluated and flagged in the result.
    """
    raise NotImplementedError("task w1-3")
