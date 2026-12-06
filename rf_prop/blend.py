"""Smooth hand-off between the two-ray model (near) and the terrain model (far).

Owned by the coordinator; implemented. See DESIGN.md section 8, "The blend".

The weight runs from 0 (all near model) at start_m to 1 (all far model) at end_m along the
ground distance between tag and drone. It uses the smoothstep polynomial 3w^2 - 2w^3, whose
slope is zero at both ends, so the blended loss has no jump in level or in slope. The weight
depends on distance only, never on anything random.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .types import FloatArray


def blend_weight(ground_distance_m: ArrayLike, start_m: float, end_m: float) -> FloatArray:
    """Weight of the far model, 0 to 1, for each ground distance."""
    if not (0 <= start_m < end_m):
        raise ValueError(f"need 0 <= start_m < end_m, got {start_m}, {end_m}")
    d = np.asarray(ground_distance_m, dtype=float)
    w = np.clip((d - start_m) / (end_m - start_m), 0.0, 1.0)
    return w * w * (3.0 - 2.0 * w)


def blend_loss_db(
    near_loss_db: ArrayLike,
    far_loss_db: ArrayLike,
    ground_distance_m: ArrayLike,
    start_m: float,
    end_m: float,
) -> tuple[FloatArray, FloatArray]:
    """Blend two losses in decibels. Returns (blended loss in dB, far-model weight).

    Both losses must describe the same quantity: the loss from an isotropic transmitter to the
    receiving antenna's terminals, including the receiving antenna's gain (docs/INTERFACES.md,
    "The quantity that gets blended"). Where the weight is exactly 0 or 1 the other input is
    ignored, so it may be NaN there (for example, the far model outside its range).
    """
    w = blend_weight(ground_distance_m, start_m, end_m)
    near = np.asarray(near_loss_db, dtype=float)
    far = np.asarray(far_loss_db, dtype=float)
    near_part = np.where(w < 1.0, (1.0 - w) * near, 0.0)
    far_part = np.where(w > 0.0, w * far, 0.0)
    return near_part + far_part, w
