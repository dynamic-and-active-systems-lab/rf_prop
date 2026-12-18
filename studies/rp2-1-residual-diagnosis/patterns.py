"""Pattern CSV files (contract section 7, "Antenna pattern CSV") of the half-wave dipole with its
null filled by a constant floor (step 2).

Power gain, linear: G_F(theta) = G_dip(theta) + G_peak 10^(-F/10), with G_dip the ideal thin
half-wave dipole (rf_prop.antenna.half_wave_dipole: Balanis, Antenna Theory, 4th ed., 2016, section
4.6) and G_peak its peak, 1.6409 (2.15 dBi). F = infinity is the ideal dipole, written with -inf at the
two axis points. The floor makes the pattern integrate to slightly more than 4 pi (by 10^(-F/10) G_peak
over the sphere: +0.41 dB at F = 10 dB, +0.04 dB at F = 20 dB); the per-tag offset absorbs a constant,
so this is left as it is. The constant floor is a stand-in for how much fill the data want, not a
model of the antenna (brief, step 2).

Grid: theta every 0.25 degrees, phi every 90 degrees (the dipole does not vary with phi). rf_prop
interpolates a table bilinearly in linear power, so between grid points the ideal null is filled a
little: at 0.125 degrees from the axis the interpolated gain is half the 0.25-degree value, -50.2 dBi,
against the exact -53.2 dBi (rf_prop.antenna.half_wave_dipole). null_csv_check.csv measures the effect
on the link at every pulse.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

THETA_STEP_DEG = 0.25
PHI_STEP_DEG = 90.0
FREQUENCY_HZ = 173.8e6          # the Cumbria tags' band; the half-wave pattern's shape does not depend on it
F_TABLE_DB = (10.0, 15.0, 20.0, 25.0, 30.0, 40.0, math.inf)                 # the brief's values
# The profile: every 2 dB from 0 to 50, 60, and the brief's values (15 and 25 are off the 2 dB grid).
F_PROFILE_DB = tuple(sorted(set(float(f) for f in np.arange(0.0, 50.01, 2.0)) | {60.0} | set(F_TABLE_DB)))


def label(f_db: float) -> str:
    return "Finf" if math.isinf(f_db) else f"F{f_db:g}"


def pattern_gain_dbi(theta_deg: np.ndarray, f_db: float) -> np.ndarray:
    from rf_prop import antenna
    g = 10.0 ** (np.asarray(antenna.half_wave_dipole().gain_dbi(theta_deg, 0.0), float) / 10.0)
    peak = 10.0 ** (float(antenna.half_wave_dipole().gain_dbi(90.0, 0.0)) / 10.0)
    if math.isfinite(f_db):
        g = g + peak * 10.0 ** (-f_db / 10.0)
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(g)


def write_pattern(path: Path, f_db: float) -> Path:
    theta = np.round(np.arange(0.0, 180.0 + THETA_STEP_DEG / 2, THETA_STEP_DEG), 6)
    phi = np.arange(0.0, 360.0, PHI_STEP_DEG)
    g = pattern_gain_dbi(theta, f_db)
    fill = "none (ideal dipole, exact nulls)" if math.isinf(f_db) else f"{f_db:g} dB below the peak"
    lines = [f"# frequency_hz: {FREQUENCY_HZ:.6g}",
             f"# source: rf_prop study rp2-1, ideal half-wave dipole (Balanis 2016, section 4.6) plus a constant "
             f"power floor {fill}; a stand-in, not an antenna model",
             "theta_deg,phi_deg,gain_dbi"]
    for t, gv in zip(theta, g):
        s = "-inf" if np.isneginf(gv) else f"{gv:.6f}"
        for p in phi:
            lines.append(f"{t:g},{p:g},{s}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path
