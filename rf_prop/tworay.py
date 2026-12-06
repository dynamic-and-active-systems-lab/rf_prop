"""Two-ray (direct plus ground-reflected) propagation over flat ground. Owned by task w1-2.

Flat ground at the tag's ground height. Heights are above that ground. The ground is smooth and
uniform with the given electrical constants.

Sources, all downloaded from itu.int on 2026-12-06:

- ITU-R P.527-6 (09/2021), "Electrical characteristics of the surface of the Earth", the edition
  in force: ground constants (its section 5 models) and the Fresnel reflection coefficients
  (its equations 91 and 92).
- ITU-R P.528-5 (09/2021), "A propagation prediction method for aeronautical mobile and
  radionavigation services using the VHF, UHF and SHF bands": free-space loss (its equation 25)
  and the two-ray sum (its equations 61 to 66), used here on a flat earth.

Time convention: fields vary as exp(+j 2 pi f t), so the complex relative permittivity is
eps' - j eps'' (P.527-6 equation 1b) and a ray of length r carries the phase exp(-j k r).

Left out by design (see the task report, docs/reports/w1-2-two-ray.md): the surface wave,
ground roughness, vegetation and the earth's curvature.
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .types import FloatArray, GroundConstants, Polarization, TwoRayResult

logger = logging.getLogger(__name__)

# A receiving or transmitting antenna, seen by the two-ray model: given the elevation angle in
# degrees of a ray's direction as seen from that antenna (toward the other antenna for the
# direct ray, toward the reflection point for the reflected ray; negative below the antenna's
# horizontal), return the antenna's field amplitude gain relative to isotropic (the square root
# of its power gain, linear). See docs/INTERFACES.md section 5.
AmplitudeGain = Callable[[FloatArray], FloatArray]

GROUND_TYPES = ("sea_water", "fresh_water", "wet_ground", "medium_dry_ground", "very_dry_ground")

# Vacuum permittivity as P.527-6 section 2 gives it; speed of light is the SI defined value.
EPSILON_0_F_PER_M = 8.854187817e-12
SPEED_OF_LIGHT_M_PER_S = 299_792_458.0

# --- Ground types ------------------------------------------------------------------------------
#
# P.527-6 no longer names "wet ground", "medium dry ground" and so on. Those are the curves of
# its predecessor P.527-3, kept in P.527-6 only as a graph (its Attachment, Figure 24). The
# current edition gives equations for water (section 5.1) and for soil as a function of texture
# and volumetric water content (section 5.2). Each name in GROUND_TYPES maps onto them so:
#
# - sea_water: P.527-6 equations 14 to 27 at 20 deg C and salinity 35 g/kg, the conditions of
#   its Figure 2 and of Figure 24's "sea water (average salinity), 20 deg C".
# - fresh_water: P.527-6 equations 5 to 13 (pure water) at 20 deg C, the conditions of Figure 2.
#   Dissolved salts in real fresh water add conductivity that pure water lacks; at 150 MHz pure
#   water's own dielectric loss is about the same size (equivalent to 0.005 S/m).
# - the three soils: P.527-6 equations 57 to 70 for silty loam (its Table 2, soil 3) at 23 deg C,
#   the soil and temperature of its Figures 14 and 16, with volumetric water content
#     wet_ground         0.5   P.527-6 section 3's "wet soil", and Figure 14
#     medium_dry_ground  0.3   chosen by this task: gives relative permittivity 14.9 at 150 MHz,
#                              matching the 15 of Figure 24's "medium dry ground"
#     very_dry_ground    0.07  P.527-6 section 3's "dry soil", and Figure 16
#   No water content reproduces Figure 24's "very dry ground" (permittivity 3, conductivity
#   1e-4 S/m) at VHF; see the task report.

_WATER_TEMPERATURE_C = 20.0
_SEA_SALINITY_G_PER_KG = 35.0
_SOIL_TEMPERATURE_C = 23.0
# P.527-6 Table 2, soil 3 (silty loam): percent sand, percent clay, specific gravity rho_s,
# bulk density rho_b in g/cm^3.
_SILTY_LOAM = (30.63, 13.48, 2.59, 1.5750)
_SOIL_WATER_CONTENT = {"wet_ground": 0.5, "medium_dry_ground": 0.3, "very_dry_ground": 0.07}


def _water_debye_terms(temperature_c: float) -> tuple[float, float, float, float, float]:
    """Debye parameters of pure water, P.527-6 equations 8 to 13 (frequencies in GHz)."""
    theta = 300.0 / (temperature_c + 273.15) - 1.0  # eq. 11
    eps_s = 77.66 + 103.3 * theta  # eq. 8
    eps_1 = 0.0671 * eps_s  # eq. 9
    eps_inf = 3.52 - 7.52 * theta  # eq. 10
    f1_ghz = 20.20 - 146.4 * theta + 316.0 * theta**2  # eq. 12
    f2_ghz = 39.8 * f1_ghz  # eq. 13
    return eps_s, eps_1, eps_inf, f1_ghz, f2_ghz


def _sea_water_permittivity(frequency_ghz: float, temperature_c: float, salinity_g_per_kg: float) -> complex:
    """Complex relative permittivity eps' - j eps'' of sea water, P.527-6 equations 14 to 27.

    With salinity 0 this is pure water, P.527-6 equations 5 to 7, as the Recommendation notes
    after its equation 27.
    """
    f, t, s = frequency_ghz, temperature_c, salinity_g_per_kg
    eps_s, eps_1, eps_inf, f1, f2 = _water_debye_terms(t)
    eps_ss = eps_s * np.exp(-3.33330e-3 * s + 4.74868e-6 * s**2)  # eq. 17
    f1s = f1 * (
        1 + s * (2.3232e-3 - 7.9208e-5 * t + 3.6764e-6 * t**2 + 3.5594e-7 * t**3 + 8.9795e-9 * t**4)
    )  # eq. 18
    eps_1s = eps_1 * np.exp(-6.28908e-3 * s + 1.76032e-4 * s**2 - 9.22144e-5 * t * s)  # eq. 19
    f2s = f2 * (1 + s * (-1.99723e-2 + 1.81176e-4 * t))  # eq. 20
    eps_infs = eps_inf * (1 + s * (-2.04265e-3 + 1.57883e-4 * t))  # eq. 21
    sigma35 = 2.903602 + 8.607e-2 * t + 4.738817e-4 * t**2 - 2.991e-6 * t**3 + 4.3047e-9 * t**4  # eq. 23
    r15 = s * (37.5109 + 5.45216 * s + 1.4409e-2 * s**2) / (1004.75 + 182.283 * s + s**2)  # eq. 24
    alpha0 = (6.9431 + 3.2841 * s - 9.9486e-2 * s**2) / (84.850 + 69.024 * s + s**2)  # eq. 26
    alpha1 = 49.843 - 0.2276 * s + 0.198e-2 * s**2  # eq. 27
    rt15 = 1 + alpha0 * (t - 15) / (alpha1 + t)  # eq. 25
    sigma_sw_s_per_m = sigma35 * r15 * rt15  # eq. 22
    real = (eps_ss - eps_1s) / (1 + (f / f1s) ** 2) + (eps_1s - eps_infs) / (1 + (f / f2s) ** 2) + eps_infs  # eq. 15
    imag = (
        (f / f1s) * (eps_ss - eps_1s) / (1 + (f / f1s) ** 2)
        + (f / f2s) * (eps_1s - eps_infs) / (1 + (f / f2s) ** 2)
        + 18 * sigma_sw_s_per_m / f
    )  # eq. 16
    return complex(real, -imag)  # eq. 14


def _soil_permittivity(
    frequency_ghz: float,
    temperature_c: float,
    water_content: float,
    sand_pct: float,
    clay_pct: float,
    specific_gravity: float,
    bulk_density_g_per_cm3: float,
) -> complex:
    """Complex relative permittivity eps' - j eps'' of soil, P.527-6 equations 58 to 70.

    water_content is the volumetric water content m_v, m^3/m^3. The PDF's text layer loses
    superscripts. Here m_v is raised to the powers beta' and beta'' in equations 59 and 60, as
    in the model P.527-6 adopts (Peplinski, Ulaby and Dobson, 1995). That reading reproduces
    P.527-6 Figures 14 and 16 (tests/test_tworay.py); multiplying instead misses them by 20 to
    100 percent.
    """
    f, mv = frequency_ghz, water_content
    sand, clay, rho_s, rho_b = sand_pct, clay_pct, specific_gravity, bulk_density_g_per_cm3
    if not 0 < mv <= 1:
        raise ValueError(f"water_content must be in (0, 1], got {mv}")
    eps_s, eps_1, eps_inf, f1, f2 = _water_debye_terms(temperature_c)
    sigma1 = 0.0467 + 0.2204 * rho_b - 0.004111 * sand - 0.006614 * clay  # eq. 69
    sigma2 = -1.645 + 1.939 * rho_b - 0.0225622 * sand + 0.01594 * clay  # eq. 70
    sigma_eff_re = (f / 1.35) * (sigma1 - sigma2) / (1 + (f / 1.35) ** 2)  # eq. 67
    sigma_eff_im = sigma2 + (sigma1 - sigma2) / (1 + (f / 1.35) ** 2)  # eq. 68
    porosity_term = (rho_s - rho_b) / (rho_s * mv)
    eps_fw_re = (
        (eps_s - eps_1) / (1 + (f / f1) ** 2)
        + (eps_1 - eps_inf) / (1 + (f / f2) ** 2)
        + eps_inf
        + 18 * sigma_eff_re / f * porosity_term
    )  # eq. 65
    eps_fw_im = (
        (f / f1) * (eps_s - eps_1) / (1 + (f / f1) ** 2)
        + (f / f2) * (eps_1 - eps_inf) / (1 + (f / f2) ** 2)
        + 18 * sigma_eff_im / f * porosity_term
    )  # eq. 66
    alpha = 0.65  # eq. 64
    eps_sm = (1.01 + 0.44 * rho_s) ** 2 - 0.062  # eq. 61
    beta_re = 1.2748 - 0.00519 * sand - 0.00152 * clay  # eq. 62
    beta_im = 1.33797 - 0.00603 * sand - 0.00166 * clay  # eq. 63
    if eps_fw_re <= 0 or eps_fw_im < 0:
        # For silty loam at 150 MHz this happens below a water content of about 0.05.
        raise ValueError(
            f"P.527-6 soil model has no real solution at {f} GHz and water content {mv}: "
            "the free-water permittivity (eqs. 65, 66) goes negative"
        )
    base_re = 1 + rho_b / rho_s * (eps_sm**alpha - 1) + mv**beta_re * eps_fw_re**alpha - mv
    real = base_re ** (1 / alpha)  # eq. 59
    imag = (mv**beta_im * eps_fw_im**alpha) ** (1 / alpha)  # eq. 60
    return complex(real, -imag)  # eq. 58


def _constants_from_permittivity(eps: complex, frequency_hz: float) -> GroundConstants:
    """Real permittivity and equivalent conductivity from eps' - j eps''.

    sigma = 2 pi f eps_0 eps'' (P.527-6 equation 3a). This folds all loss, dipole loss included,
    into the conductivity, so reflection_coefficient rebuilds the same complex permittivity.
    """
    return GroundConstants(
        relative_permittivity=float(eps.real),
        conductivity_s_per_m=float(-eps.imag * 2 * np.pi * frequency_hz * EPSILON_0_F_PER_M),
    )


def _check_frequency(frequency_hz: float) -> None:
    if not (np.isfinite(frequency_hz) and frequency_hz > 0):
        raise ValueError(f"frequency_hz must be positive and finite, got {frequency_hz}")


def _check_polarization(polarization: str) -> None:
    if polarization not in ("vertical", "horizontal"):
        raise ValueError(f"polarization must be 'vertical' or 'horizontal', got {polarization!r}")


def ground_constants(ground_type: str, frequency_hz: float) -> GroundConstants:
    """Ground constants from ITU-R P.527 for one of GROUND_TYPES at a frequency.

    Uses the equations of P.527-6 (09/2021). How each name maps onto them is in the "Ground
    types" comment in this module. The conductivity returned is the equivalent conductivity of
    P.527-6 equation 3a, which includes dielectric loss.
    """
    if ground_type not in GROUND_TYPES:
        raise ValueError(f"ground_type must be one of {GROUND_TYPES}, got {ground_type!r}")
    _check_frequency(frequency_hz)
    f_ghz = frequency_hz / 1e9
    # P.527-6 plots these models from 0.1 GHz; its scope runs to 1000 GHz. Evaluated anyway.
    if not 0.1 <= f_ghz <= 1000:
        logger.warning("ground_constants at %.4g Hz: outside 0.1 to 1000 GHz, where P.527-6 shows its models", frequency_hz)
    if ground_type == "sea_water":
        eps = _sea_water_permittivity(f_ghz, _WATER_TEMPERATURE_C, _SEA_SALINITY_G_PER_KG)
    elif ground_type == "fresh_water":
        eps = _sea_water_permittivity(f_ghz, _WATER_TEMPERATURE_C, 0.0)
    else:
        eps = _soil_permittivity(f_ghz, _SOIL_TEMPERATURE_C, _SOIL_WATER_CONTENT[ground_type], *_SILTY_LOAM)
    return _constants_from_permittivity(eps, frequency_hz)


def _complex_permittivity(ground: GroundConstants, frequency_hz: float) -> complex:
    """eps' - j sigma / (2 pi f eps_0), P.527-6 equation 1b."""
    if not ground.relative_permittivity >= 1:
        raise ValueError(f"ground.relative_permittivity must be at least 1, got {ground.relative_permittivity}")
    if not ground.conductivity_s_per_m >= 0:
        raise ValueError(f"ground.conductivity_s_per_m must be non-negative, got {ground.conductivity_s_per_m}")
    return complex(
        ground.relative_permittivity,
        -ground.conductivity_s_per_m / (2 * np.pi * frequency_hz * EPSILON_0_F_PER_M),
    )


def _fresnel(sin_psi: NDArray[np.float64], eps: complex, polarization: Polarization) -> NDArray[np.complex128]:
    """Fresnel coefficient at grazing angle psi for complex relative permittivity eps.

    P.527-6 equations 91 (vertical) and 92 (horizontal), written there with the angle of
    incidence theta from the normal; here cos(theta) = sin(psi), sin^2(theta) = cos^2(psi).
    """
    # Principal square root. Im(eps) <= 0 and Re(eps) >= 1 keep its real part positive.
    root = np.sqrt(eps - (1.0 - sin_psi * sin_psi))
    if polarization == "horizontal":
        return (sin_psi - root) / (sin_psi + root)  # eq. 92
    return (eps * sin_psi - root) / (eps * sin_psi + root)  # eq. 91


def reflection_coefficient(
    grazing_angle_deg: ArrayLike, frequency_hz: float, ground: GroundConstants, polarization: Polarization
) -> NDArray[np.complex128]:
    """Complex Fresnel reflection coefficient of the ground at each grazing angle.

    grazing_angle_deg is the angle above the ground, 0 to 90 degrees. The sign convention is
    that of ITU-R P.527-6 equations 91 and 92, with fields varying as exp(+j 2 pi f t): both
    polarizations are exactly -1 at grazing incidence; at normal incidence the vertical
    coefficient is minus the horizontal one (P.527-6 eq. 96); over a perfect conductor the
    vertical coefficient is +1 and the horizontal -1. ITU-R P.528-5 section 9 computes the
    same coefficients by another route, with the opposite sign of phase (its fields vary as
    exp(-j 2 pi f t)); tests/test_tworay.py compares the two.
    """
    _check_frequency(frequency_hz)
    _check_polarization(polarization)
    psi_deg = np.asarray(grazing_angle_deg, dtype=float)
    if np.any(psi_deg < 0) or np.any(psi_deg > 90) or np.any(np.isnan(psi_deg)):
        raise ValueError("grazing_angle_deg must be between 0 and 90")
    eps = _complex_permittivity(ground, frequency_hz)
    return np.asarray(_fresnel(np.sin(np.radians(psi_deg)), eps, polarization), dtype=np.complex128)


def _amplitude(gain: AmplitudeGain | None, elevation_deg: FloatArray, name: str) -> FloatArray | float:
    if gain is None:
        return 1.0
    g = np.asarray(gain(elevation_deg), dtype=float)
    if np.any(g < 0):
        raise ValueError(f"{name} returned a negative value; it must be an amplitude gain, sqrt(power gain)")
    return g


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

    Image method over flat ground. With heights h_t, h_r and ground distance d, the direct ray
    is r1 = sqrt(d^2 + (h_r - h_t)^2), the reflected ray r2 = sqrt(d^2 + (h_r + h_t)^2), and the
    grazing angle psi = atan((h_t + h_r) / d). The two fields are summed as complex phasors:

        E / E_free(r1) = g_d + Gamma(psi) g_r (r1 / r2) exp(-j k (r2 - r1))

    This is ITU-R P.528-5 equations 61 to 66 on a flat earth (divergence factor D_v = 1, ray
    length factor F_r = r1 / r2), without that Recommendation's cap of the sum at 0 dB (its
    eq. 64), and with each ray weighted by the product of the antenna amplitude gains in its
    own direction, g_d and g_r (docs/INTERFACES.md section 5). The loss is the free-space loss
    over r1, 20 log10(4 pi r1 / lambda) (P.528-5 eq. 25), minus 20 log10 |E / E_free(r1)|.

    Elevation angles passed to the gain functions, in degrees, negative below the antenna's
    horizontal: at the tag, atan2(h_r - h_t, d) for the direct ray and -psi for the reflected
    ray; at the drone, atan2(h_t - h_r, d) for the direct ray and -psi for the reflected ray.

    A tag exactly on the ground (h_t = 0) gives a finite loss set by 1 + Gamma; that close to
    the ground the surface wave, which this model leaves out, is no longer negligible. Where
    the two rays cancel exactly the loss is +inf.
    """
    _check_frequency(frequency_hz)
    _check_polarization(polarization)
    ht, hr, d = np.broadcast_arrays(
        np.asarray(tx_height_agl_m, dtype=float),
        np.asarray(rx_height_agl_m, dtype=float),
        np.asarray(ground_distance_m, dtype=float),
    )
    for name, value in (("tx_height_agl_m", ht), ("rx_height_agl_m", hr), ("ground_distance_m", d)):
        if not np.all(value >= 0) or not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must be finite and non-negative")
    eps = _complex_permittivity(ground, frequency_hz)

    dh = hr - ht
    sh = hr + ht
    r1 = np.hypot(d, dh)
    r2 = np.hypot(d, sh)
    if np.any(r1 == 0):
        raise ValueError("ground_distance_m is 0 where the antennas are at the same height: they coincide")
    # r2 - r1 without cancellation at long range: (r2^2 - r1^2) / (r1 + r2) = 4 h_t h_r / (r1 + r2).
    path_difference_m = 4.0 * ht * hr / (r1 + r2)
    sin_psi = sh / r2
    psi_deg = np.degrees(np.arctan2(sh, d))
    gamma = _fresnel(sin_psi, eps, polarization)

    wavelength_m = SPEED_OF_LIGHT_M_PER_S / frequency_hz
    k_per_m = 2.0 * np.pi / wavelength_m

    if tx_amplitude_gain is None and rx_amplitude_gain is None:
        g_direct: FloatArray | float = 1.0
        g_reflected: FloatArray | float = 1.0
    else:
        direct_at_tx_deg = np.degrees(np.arctan2(dh, d))
        g_direct = _amplitude(tx_amplitude_gain, direct_at_tx_deg, "tx_amplitude_gain") * _amplitude(
            rx_amplitude_gain, -direct_at_tx_deg, "rx_amplitude_gain"
        )
        g_reflected = _amplitude(tx_amplitude_gain, -psi_deg, "tx_amplitude_gain") * _amplitude(
            rx_amplitude_gain, -psi_deg, "rx_amplitude_gain"
        )

    field = g_direct + gamma * g_reflected * (r1 / r2) * np.exp(-1j * k_per_m * path_difference_m)
    with np.errstate(divide="ignore"):
        loss_db = 20.0 * np.log10(4.0 * np.pi * r1 / wavelength_m) - 20.0 * np.log10(np.abs(field))

    return TwoRayResult(
        transmission_loss_db=np.asarray(loss_db, dtype=float),
        direct_length_m=np.asarray(r1, dtype=float),
        reflected_length_m=np.asarray(r2, dtype=float),
        grazing_angle_deg=np.asarray(psi_deg, dtype=float),
        reflection_coefficient=np.asarray(gamma, dtype=np.complex128),
    )
