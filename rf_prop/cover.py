"""Loss in the vegetation over and around a tag. Owned by the coordinator.

ITU-R P.833-10 (09/2021), "Attenuation in vegetation", section 2.1, terrestrial path with one
terminal in woodland, equation (1):

    A_ev = A_m [1 - exp(-d gamma / A_m)]    dB

with d the length of the path inside the vegetation (m), gamma the specific attenuation for
very short vegetative paths (dB/m) and A_m the maximum attenuation for one terminal within that
vegetation (dB). P.833-10 notes after equation (1) that A_m corresponds to the clutter loss
usually quoted for a terminal obstructed by ground cover.

The tag is the terminal in the vegetation. The direct path from the tag toward the drone, at
elevation angle e above the horizontal, leaves the vegetation either through its top, after
(canopy height - tag height) / sin e, or through its side, after extent / cos e; d is the shorter.
That geometry is this module's (P.833-10 Figure 3 draws the same quantities for a slant path);
P.833-10's own slant-path models (section 2.2) are fitted at 1 to 2 GHz and are not used.

Defaults when a scenario gives no values:
- gamma = 0.04 dB/m: P.833-10 Table 1, the only entry near VHF (105.9 MHz, horizontal
  polarization). P.833-10 says vertical polarization tends to see more below about 1 GHz.
- A_m = 1.37 f^0.42 dB, f in MHz: P.833-10 equation (2), the fit for forest-parks in
  St. Petersburg measured at 105.9 to 2117.5 MHz (about 11.9 dB at 173 MHz).
These are starting points to be fitted against measurements, not site values.
"""

from __future__ import annotations

import numpy as np

DEFAULT_SPECIFIC_ATTENUATION_DB_PER_M = 0.04  # P.833-10 Table 1, 105.9 MHz, horizontal
A1_DB = 1.37  # P.833-10 equation (2), St. Petersburg forest-parks, 105.9-2117.5 MHz
ALPHA = 0.42


def default_max_attenuation_db(frequency_hz: float) -> float:
    """P.833-10 equation (2) with the St. Petersburg fit."""
    return A1_DB * (frequency_hz / 1e6) ** ALPHA


def path_in_cover_m(cover, tag_height_agl_m: float, elevation_deg):
    """Length of the straight path from the tag to the edge of its cover, m. Infinite where the
    path never leaves it (pointing down or level, with no extent limit)."""
    e = np.radians(np.asarray(elevation_deg, dtype=float))
    above_m = max(cover.canopy_height_m - tag_height_agl_m, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        through_top = np.where(np.sin(e) > 0, above_m / np.sin(e), np.inf)
        through_side = np.inf if cover.extent_m is None else np.where(np.cos(e) > 0, cover.extent_m / np.cos(e), np.inf)
    return np.minimum(through_top, through_side)


def cover_loss_db(cover, frequency_hz: float, tag_height_agl_m: float, elevation_deg):
    """Excess loss in the tag's cover toward a direction elevation_deg above the horizontal, dB.
    0 for no cover. Vectorized over elevation_deg."""
    if cover is None:
        return np.zeros(np.shape(elevation_deg)) if np.ndim(elevation_deg) else 0.0
    gamma = cover.specific_attenuation_db_per_m
    gamma = DEFAULT_SPECIFIC_ATTENUATION_DB_PER_M if gamma is None else gamma
    a_m = cover.max_attenuation_db
    a_m = default_max_attenuation_db(frequency_hz) if a_m is None else a_m
    d = path_in_cover_m(cover, tag_height_agl_m, elevation_deg)
    if a_m <= 0:
        out = np.zeros(np.shape(d))
    else:
        out = a_m * (1.0 - np.exp(-d * gamma / a_m))  # P.833-10 equation (1); exp(-inf) = 0
    return float(out) if np.ndim(out) == 0 else out
