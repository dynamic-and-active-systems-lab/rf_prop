"""Tests for the two-ray model, uavrt_sim/models/tworay.py (task w1-2).

References: ITU-R P.527-6 (09/2021) figures and ITU-R P.528-5 (09/2021) section 9, described in
tests/data/tworay/SOURCE.md; closed-form limits of the two-ray sum (plane-earth law, free space,
interference maxima and minima from the path difference).
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import pytest

from uavrt_sim.models import tworay
from uavrt_sim.models.types import GroundConstants

DATA = Path(__file__).parent / "data" / "tworay"
F_HZ = 150e6
C_M_PER_S = 299_792_458.0
WAVELENGTH_M = C_M_PER_S / F_HZ
# A near-perfect conductor: |Gamma| = 1 to within 1e-4 at 150 MHz down to 0.5 degrees grazing.
CONDUCTOR = GroundConstants(relative_permittivity=1.0, conductivity_s_per_m=1e12)
MEDIUM_DRY = tworay.ground_constants("medium_dry_ground", F_HZ)


def free_space_loss_db(r_m):
    """20 log10(4 pi r / lambda), ITU-R P.528-5 eq. 25 written in meters and hertz."""
    return 20 * np.log10(4 * np.pi * np.asarray(r_m) / WAVELENGTH_M)


# --- Ground constants -------------------------------------------------------------------------


def test_ground_constants_all_types_physical():
    for name in tworay.GROUND_TYPES:
        g = tworay.ground_constants(name, F_HZ)
        assert g.relative_permittivity >= 1
        assert g.conductivity_s_per_m > 0


def test_ground_constants_against_legacy_class_values_at_150_mhz():
    """Each name lands near the class it is named for in P.527-6 Figure 24 (the P.527-3 curves).

    Permittivity labels on that figure's axis: sea 70, fresh water 80, wet ground 30, medium dry
    ground 15. Conductivity at 150 MHz read off the same figure, roughly: sea 5 S/m, wet ground
    1e-2 to 5e-2, medium dry ground 2e-3 to 5e-3. Very dry ground (3 and 1e-4 S/m) is not
    reproduced by P.527-6's soil model; that is checked to be so, and reported.
    """
    sea = tworay.ground_constants("sea_water", F_HZ)
    assert sea.relative_permittivity == pytest.approx(70, abs=2.5)
    assert sea.conductivity_s_per_m == pytest.approx(5, rel=0.1)
    assert tworay.ground_constants("fresh_water", F_HZ).relative_permittivity == pytest.approx(80, abs=1)
    wet = tworay.ground_constants("wet_ground", F_HZ)
    assert wet.relative_permittivity == pytest.approx(30, abs=1)
    assert 1e-2 <= wet.conductivity_s_per_m <= 5e-2
    assert MEDIUM_DRY.relative_permittivity == pytest.approx(15, abs=0.5)
    # Ten times the legacy curve's conductivity: P.527-6's soil model is lossier at VHF.
    assert 1e-3 <= MEDIUM_DRY.conductivity_s_per_m <= 5e-2
    very_dry = tworay.ground_constants("very_dry_ground", F_HZ)
    assert very_dry.relative_permittivity == pytest.approx(3.78, abs=0.01)
    assert very_dry.conductivity_s_per_m > 50 * 1e-4


def test_ground_constants_rejects_bad_input():
    with pytest.raises(ValueError, match="ground_type"):
        tworay.ground_constants("swamp", F_HZ)
    with pytest.raises(ValueError, match="frequency_hz"):
        tworay.ground_constants("wet_ground", 0.0)


def test_ground_constants_round_trip_complex_permittivity():
    """Equivalent conductivity (P.527-6 eq. 3a) rebuilds the same complex permittivity (eq. 1b)."""
    eps = tworay._soil_permittivity(0.15, 23, 0.5, *tworay._SILTY_LOAM)
    g = tworay._constants_from_permittivity(eps, F_HZ)
    assert tworay._complex_permittivity(g, F_HZ) == pytest.approx(eps, rel=1e-12)


def test_soil_model_breaks_down_when_too_dry():
    with pytest.raises(ValueError, match="no real solution"):
        tworay._soil_permittivity(0.15, 23, 0.03, *tworay._SILTY_LOAM)


def _figure_readings():
    with open(DATA / "p527_6_figure_readings.csv") as fh:
        rows = [line for line in fh if not line.startswith("#")]
    return list(csv.DictReader(rows))


def _model_permittivity(material: str, f_ghz: float) -> complex:
    if material == "pure_water_20C":
        return tworay._sea_water_permittivity(f_ghz, 20, 0)
    if material == "sea_water_20C_35ppt":
        return tworay._sea_water_permittivity(f_ghz, 20, 35)
    if material == "silty_loam_mv0.5_23C":
        return tworay._soil_permittivity(f_ghz, 23, 0.5, *tworay._SILTY_LOAM)
    if material == "silty_loam_mv0.07_23C":
        return tworay._soil_permittivity(f_ghz, 23, 0.07, *tworay._SILTY_LOAM)
    if material == "silty_clay_mv0.5_23C":
        # P.527-6 Table 2, soil 4.
        return tworay._soil_permittivity(f_ghz, 23, 0.5, 5.02, 47.38, 2.56, 1.4758)
    raise KeyError(material)


@pytest.mark.reference
@pytest.mark.parametrize("row", _figure_readings(), ids=lambda r: f"fig{r['figure']}-{r['material']}-{r['frequency_ghz']}GHz-{r['quantity']}")
def test_against_p527_6_figures(row):
    f_ghz = float(row["frequency_ghz"])
    eps = _model_permittivity(row["material"], f_ghz)
    if row["quantity"] == "eps_real":
        got = eps.real
    elif row["quantity"] == "eps_imag":
        got = -eps.imag
    else:
        # Emissivity at normal incidence, 1 - |r|^2 (P.527-6 eq. 90), through the public API.
        g = tworay._constants_from_permittivity(eps, f_ghz * 1e9)
        got = 1 - abs(tworay.reflection_coefficient(90.0, f_ghz * 1e9, g, "vertical")) ** 2
    assert got == pytest.approx(float(row["value"]), abs=float(row["read_uncertainty"]))


# --- Reflection coefficient -------------------------------------------------------------------


@pytest.mark.parametrize("pol", ["vertical", "horizontal"])
@pytest.mark.parametrize("ground_type", tworay.GROUND_TYPES)
def test_reflection_tends_to_minus_one_at_grazing(ground_type, pol):
    g = tworay.ground_constants(ground_type, F_HZ)
    assert tworay.reflection_coefficient(0.0, F_HZ, g, pol) == pytest.approx(-1, abs=1e-12)
    psi = np.array([3.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.001])
    err = np.abs(tworay.reflection_coefficient(psi, F_HZ, g, pol) + 1)
    assert np.all(np.diff(err) < 0)
    assert err[-1] < 0.01


def test_brewster_minimum_lossless_ground_is_zero_at_brewster_angle():
    """Lossless ground: r_v = 0 exactly at tan(psi_B) = 1 / sqrt(eps_r); r_h has no zero."""
    eps_r = 15.0
    g = GroundConstants(relative_permittivity=eps_r, conductivity_s_per_m=0.0)
    psi_b = np.degrees(np.arctan(1 / np.sqrt(eps_r)))
    assert abs(tworay.reflection_coefficient(psi_b, F_HZ, g, "vertical")) < 1e-12
    psi = np.linspace(0, 90, 9001)
    rh = np.abs(tworay.reflection_coefficient(psi, F_HZ, g, "horizontal"))
    assert np.all(np.diff(rh) < 0)  # |r_h| falls monotonically from 1 at grazing
    assert rh.min() > 0.5


@pytest.mark.parametrize("ground_type", ["wet_ground", "medium_dry_ground", "very_dry_ground", "sea_water"])
def test_vertical_minimum_near_brewster_angle_lossy_ground(ground_type):
    g = tworay.ground_constants(ground_type, F_HZ)
    psi = np.linspace(0.01, 90, 90000)
    rv = np.abs(tworay.reflection_coefficient(psi, F_HZ, g, "vertical"))
    rh = np.abs(tworay.reflection_coefficient(psi, F_HZ, g, "horizontal"))
    i = int(np.argmin(rv))
    # A single interior minimum, well below the horizontal coefficient there.
    assert 0 < i < len(psi) - 1
    assert rv[i] < 0.6 * rh[i]
    # Near the lossless Brewster angle of |eps| (the pseudo-Brewster angle).
    eps = tworay._complex_permittivity(g, F_HZ)
    psi_b = np.degrees(np.arctan(1 / np.sqrt(abs(eps))))
    assert psi[i] == pytest.approx(psi_b, abs=1.5)


@pytest.mark.parametrize("pol", ["vertical", "horizontal"])
def test_conductor_reflects_fully(pol):
    psi = np.linspace(0, 90, 181)
    r = tworay.reflection_coefficient(psi, F_HZ, CONDUCTOR, pol)
    assert np.allclose(np.abs(r), 1, atol=1e-4)
    if pol == "horizontal":
        assert np.allclose(r, -1, atol=1e-4)
    else:
        assert np.allclose(r[psi >= 1], 1, atol=1e-3)


def test_reflection_magnitude_at_most_one_and_normal_incidence_sign():
    for name in tworay.GROUND_TYPES:
        g = tworay.ground_constants(name, F_HZ)
        psi = np.linspace(0, 90, 361)
        for pol in ("vertical", "horizontal"):
            assert np.all(np.abs(tworay.reflection_coefficient(psi, F_HZ, g, pol)) <= 1 + 1e-12)
        # P.527-6 eq. 96: r_v = -r_h at normal incidence.
        rv = tworay.reflection_coefficient(90.0, F_HZ, g, "vertical")
        rh = tworay.reflection_coefficient(90.0, F_HZ, g, "horizontal")
        assert rv == pytest.approx(-rh, abs=1e-12)


def _p528_reflection(psi_rad, f_mhz, eps_r, sigma, pol):
    """ITU-R P.528-5 section 9, equations 67 to 77, as printed except eq. 75 (see SOURCE.md)."""
    x = 18000 * sigma / f_mhz  # eq. 67
    y = eps_r - np.cos(psi_rad) ** 2  # eq. 68
    t = np.sqrt(y**2 + x**2) + y  # eq. 69
    p = np.sqrt(0.5 * t)  # eq. 70
    q = x / (2 * p)  # eq. 71
    s = np.sin(psi_rad)
    if pol == "horizontal":
        b = 1 / (p**2 + q**2)  # eq. 72
        a = 2 * p / (p**2 + q**2)  # eq. 73
        alpha = np.arctan2(-q, s - p)  # eq. 75
        beta = np.arctan2(q, s + p)  # eq. 76
    else:
        b = (eps_r**2 + x**2) / (p**2 + q**2)
        a = 2 * (p * eps_r + q * x) / (p**2 + q**2)
        alpha = np.arctan2(x * s - q, eps_r * s - p)  # eq. 75, with X where the PDF prints eps
        beta = np.arctan2(x * s + q, eps_r * s + p)
    r_g = np.sqrt(((1 + b * s**2) - a * s) / ((1 + b * s**2) + a * s))  # eq. 74
    return r_g, alpha - beta  # eq. 77


@pytest.mark.reference
@pytest.mark.parametrize("pol", ["vertical", "horizontal"])
@pytest.mark.parametrize("f_mhz", [125.0, 150.0, 1200.0])
@pytest.mark.parametrize("ground", [GroundConstants(15, 0.005), GroundConstants(30, 0.02), GroundConstants(70, 5.0)], ids=["p528-average", "wet", "sea"])
def test_against_p528_5_reflection_coefficients(pol, f_mhz, ground):
    psi_deg = np.array([0.05, 0.5, 1, 2, 5, 10, 20, 45, 70, 89.9])
    got = tworay.reflection_coefficient(psi_deg, f_mhz * 1e6, ground, pol)
    r_g, phi_g = _p528_reflection(np.radians(psi_deg), f_mhz, ground.relative_permittivity, ground.conductivity_s_per_m, pol)
    # P.528-5 rounds 1/(2 pi eps_0) to 18000 (exact: 17975), hence the 1e-3 allowance.
    assert np.allclose(np.abs(got), r_g, atol=1e-3)
    # Opposite time convention: P.528-5's phase is minus this module's.
    assert np.allclose(np.angle(got * np.exp(1j * phi_g)), 0, atol=2e-3)


def test_reflection_rejects_bad_input():
    with pytest.raises(ValueError, match="grazing_angle_deg"):
        tworay.reflection_coefficient(-1.0, F_HZ, MEDIUM_DRY, "vertical")
    with pytest.raises(ValueError, match="polarization"):
        tworay.reflection_coefficient(10.0, F_HZ, MEDIUM_DRY, "circular")
    with pytest.raises(ValueError, match="conductivity"):
        tworay.reflection_coefficient(10.0, F_HZ, GroundConstants(15, -1), "vertical")


# --- Two-ray: closed forms --------------------------------------------------------------------


def test_plane_earth_law_far_range_conductor():
    """d >> h, Gamma = -1: loss -> 20 log10(d^2 / (h_t h_r)), 40 dB per decade."""
    ht, hr = 2.0, 10.0
    d = np.logspace(4, 5, 11)  # 10 to 100 km: k h_t h_r / d at most 0.042 rad
    loss = tworay.two_ray(ht, hr, d, F_HZ, CONDUCTOR, "horizontal").transmission_loss_db
    plane_earth = 40 * np.log10(d) - 20 * np.log10(ht * hr)
    assert np.allclose(loss, plane_earth, atol=0.01)
    slope = np.polyfit(np.log10(d), loss, 1)[0]
    assert slope == pytest.approx(40, abs=0.01)


def test_plane_earth_law_far_range_real_ground_horizontal():
    """Over real ground 1 + Gamma_h is not zero, so the law holds only to a known offset.

    For small angles 1 + Gamma_h ~ 2 psi / sqrt(eps - 1), and the sum becomes
    |1 + Gamma e^{-j k Delta}| ~ |2 psi / sqrt(eps - 1) + j k Delta|, both terms falling as 1/d.
    The slope stays 40 dB per decade and the offset is set by their ratio.
    """
    ht, hr = 2.0, 10.0
    d = np.logspace(4, 5, 11)
    loss = tworay.two_ray(ht, hr, d, F_HZ, MEDIUM_DRY, "horizontal").transmission_loss_db
    plane_earth = 40 * np.log10(d) - 20 * np.log10(ht * hr)
    eps = tworay._complex_permittivity(MEDIUM_DRY, F_HZ)
    k = 2 * np.pi / WAVELENGTH_M
    ratio = (2 * (ht + hr) / np.sqrt(eps - 1)) / (2j * k * ht * hr)
    expected_offset_db = -20 * np.log10(abs(1 + ratio))
    assert np.allclose(loss - plane_earth, expected_offset_db, atol=0.02)
    assert abs(expected_offset_db) < 0.5
    assert np.polyfit(np.log10(d), loss, 1)[0] == pytest.approx(40, abs=0.02)


def test_high_antennas_oscillate_around_free_space():
    """Heights >> distance: the field swings between 1 - |Gamma| r1/r2 and 1 + |Gamma| r1/r2
    times free space, and its power averages to (1 + |Gamma|^2 (r1/r2)^2) times free space."""
    ht = np.linspace(10, 40, 30001)  # path difference ~ 2 h_t sweeps about 30 wavelengths
    hr, d = 400.0, 5.0
    res = tworay.two_ray(ht, hr, d, F_HZ, MEDIUM_DRY, "horizontal")
    rel = 10 ** ((free_space_loss_db(res.direct_length_m) - res.transmission_loss_db) / 20)
    rho = np.abs(res.reflection_coefficient) * res.direct_length_m / res.reflected_length_m
    assert np.all(rel <= 1 + rho + 1e-9) and np.all(rel >= 1 - rho - 1e-9)
    assert np.max(rel / (1 + rho)) == pytest.approx(1, abs=1e-4)
    assert np.min(rel / (1 - rho)) == pytest.approx(1, abs=1e-3)
    assert np.mean(rel**2) == pytest.approx(np.mean(1 + rho**2), rel=0.03)


def _height_for_path_difference(target_m, ht, d):
    """Receiver height where r2 - r1 equals target, by bisection (r2 - r1 rises with h_r)."""
    lo, hi = 0.0, 1e5
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 4 * ht * mid / (np.hypot(d, mid - ht) + np.hypot(d, mid + ht)) < target_m:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _extrema(h, loss):
    """Heights of local minima and maxima of loss on a fine grid, refined by a parabola."""
    out = {}
    for kind, sign in (("min", 1), ("max", -1)):
        y = sign * loss
        i = np.where((y[1:-1] < y[:-2]) & (y[1:-1] < y[2:]))[0] + 1
        dh = h[1] - h[0]
        den = y[i - 1] - 2 * y[i] + y[i + 1]
        out[kind] = h[i] + 0.5 * dh * (y[i - 1] - y[i + 1]) / den
    return out


def test_peaks_and_nulls_with_height_match_path_difference():
    """Fixed distance, receiver climbing, Gamma = -1: signal peaks (loss minima) where
    r2 - r1 = (n + 1/2) lambda and nulls (loss maxima) where r2 - r1 = n lambda."""
    ht, d = 10.0, 2000.0
    h = np.arange(1.0, 650.0, 0.01)
    loss = tworay.two_ray(ht, h, d, F_HZ, CONDUCTOR, "horizontal").transmission_loss_db
    ext = _extrema(h, loss)
    peaks_expected = [_height_for_path_difference((n + 0.5) * WAVELENGTH_M, ht, d) for n in range(3)]
    nulls_expected = [_height_for_path_difference(n * WAVELENGTH_M, ht, d) for n in (1, 2, 3)]
    assert np.allclose(ext["min"][:3], peaks_expected, rtol=2e-3)
    assert np.allclose(ext["max"][:3], nulls_expected, atol=0.02)
    # The small-angle form h_r = lambda d / (2 h_t) for the first null (grazing angle 6 degrees).
    assert ext["max"][0] == pytest.approx(WAVELENGTH_M * d / (2 * ht), rel=0.01)


def _crossings(x, y, target):
    """x where y crosses target, by linear interpolation between grid points."""
    z = y - target
    i = np.where(np.sign(z[:-1]) != np.sign(z[1:]))[0]
    return x[i] - z[i] * (x[i + 1] - x[i]) / (z[i + 1] - z[i])


def test_peaks_and_nulls_real_ground_include_reflection_phase():
    """Over real ground the extremes move by the phase of Gamma. The field is
    1 + |Gamma| rho exp(-j phi) with phi = k (r2 - r1) - arg(Gamma) and rho = r1 / r2, so signal
    peaks fall where phi is a multiple of 2 pi and nulls where it is an odd multiple of pi.

    Horizontal polarization, because there |Gamma| changes slowly with angle. In vertical
    polarization |Gamma| falls from about 1 to under 0.2 toward the Brewster angle, and that
    change alone moves the extremes up to 7 percent off these phase conditions.
    """
    ht, d = 10.0, 2000.0
    h = np.arange(1.0, 650.0, 0.01)
    res = tworay.two_ray(ht, h, d, F_HZ, MEDIUM_DRY, "horizontal")
    ext = _extrema(h, res.transmission_loss_db)
    k = 2 * np.pi / WAVELENGTH_M
    phi = k * (res.reflected_length_m - res.direct_length_m) - np.unwrap(np.angle(res.reflection_coefficient))
    peaks = np.sort(np.concatenate([_crossings(h, phi, 2 * np.pi * m) for m in range(-2, 4)]))
    nulls = np.sort(np.concatenate([_crossings(h, phi, np.pi * (2 * m + 1)) for m in range(-2, 4)]))
    assert len(ext["min"]) == len(peaks) and len(ext["max"]) == len(nulls)
    # |Gamma| and rho change with height too, which moves the extremes slightly off these points.
    assert np.allclose(ext["min"], peaks, rtol=0.01)
    assert np.allclose(ext["max"], nulls, rtol=0.01)
    # Where Gamma is near -1 (low angles) the first null sits near the conductor's position.
    assert ext["max"][0] == pytest.approx(_height_for_path_difference(WAVELENGTH_M, ht, d), rel=0.1)


# --- Two-ray: antenna gains -------------------------------------------------------------------


def _zero_below_horizon(elevation_deg):
    return np.where(np.asarray(elevation_deg) >= 0, 1.0, 0.0)


def test_tag_gain_zero_downward_leaves_free_space():
    """At the tag the reflected ray leaves downward (-psi), the direct ray upward."""
    d = np.array([10.0, 50, 200])
    res = tworay.two_ray(0.05, 60.0, d, F_HZ, MEDIUM_DRY, "vertical", tx_amplitude_gain=_zero_below_horizon)
    assert np.allclose(res.transmission_loss_db, free_space_loss_db(res.direct_length_m), atol=1e-9)


def test_drone_gain_zero_downward_removes_both_rays_when_drone_is_above():
    """At a drone above the tag both rays arrive from below, so both are removed."""
    res = tworay.two_ray(0.05, 60.0, 100.0, F_HZ, MEDIUM_DRY, "vertical", rx_amplitude_gain=_zero_below_horizon)
    assert np.isinf(res.transmission_loss_db)


def test_receiver_gain_zero_downward_removes_reflected_ray_when_receiver_is_below():
    """Receiver below the transmitter: its direct ray points up, its reflected ray down."""
    res = tworay.two_ray(30.0, 2.0, 100.0, F_HZ, MEDIUM_DRY, "vertical", rx_amplitude_gain=_zero_below_horizon)
    assert res.transmission_loss_db == pytest.approx(free_space_loss_db(res.direct_length_m), abs=1e-9)


def test_gain_functions_receive_contract_elevation_angles():
    seen = {"tx": [], "rx": []}

    def recorder(key):
        def gain(e):
            seen[key].append(np.array(e, dtype=float))
            return np.ones_like(e)

        return gain

    ht, hr, d = 0.1, 50.0, 80.0
    tworay.two_ray(ht, hr, d, F_HZ, MEDIUM_DRY, "vertical", recorder("tx"), recorder("rx"))
    psi = np.degrees(np.arctan((ht + hr) / d))
    up = np.degrees(np.arctan((hr - ht) / d))
    tx = sorted(float(a) for a in seen["tx"])
    rx = sorted(float(a) for a in seen["rx"])
    assert tx == pytest.approx(sorted([up, -psi]))  # direct up, reflected down
    assert rx == pytest.approx(sorted([-up, -psi]))  # both down from the drone


def test_gains_weight_each_ray_separately():
    """Amplitude gain a on the direct ray and b on the reflected ray, by hand."""
    ht, hr, d = 1.0, 40.0, 150.0
    a, b = 0.7, 0.2

    def gain(e):
        return np.where(np.asarray(e) >= 0, a, b)

    res = tworay.two_ray(ht, hr, d, F_HZ, MEDIUM_DRY, "horizontal", tx_amplitude_gain=gain)
    r1, r2 = res.direct_length_m, res.reflected_length_m
    k = 2 * np.pi / WAVELENGTH_M
    field = a / r1 * np.exp(-1j * k * r1) + b * res.reflection_coefficient / r2 * np.exp(-1j * k * r2)
    expected = -20 * np.log10(abs(field) * WAVELENGTH_M / (4 * np.pi))
    assert res.transmission_loss_db == pytest.approx(expected, abs=1e-9)


def test_isotropic_default_equals_unit_gains():
    one = lambda e: np.ones_like(e)  # noqa: E731
    a = tworay.two_ray(0.05, [10, 50, 120], 100.0, F_HZ, MEDIUM_DRY, "vertical")
    b = tworay.two_ray(0.05, [10, 50, 120], 100.0, F_HZ, MEDIUM_DRY, "vertical", one, one)
    assert np.allclose(a.transmission_loss_db, b.transmission_loss_db, atol=1e-12)


def test_negative_gain_rejected():
    with pytest.raises(ValueError, match="tx_amplitude_gain"):
        tworay.two_ray(1, 10, 100, F_HZ, MEDIUM_DRY, "vertical", tx_amplitude_gain=lambda e: -np.ones_like(e))


# --- Two-ray: shapes, inputs, outputs ---------------------------------------------------------


def test_broadcasting_and_shapes():
    ht = np.array([0.05, 0.5, 2.0])[:, None]
    hr = np.array([10.0, 30, 60, 120])[None, :]
    res = tworay.two_ray(ht, hr, 150.0, F_HZ, MEDIUM_DRY, "vertical")
    for arr in (res.transmission_loss_db, res.direct_length_m, res.reflected_length_m, res.grazing_angle_deg, res.reflection_coefficient):
        assert arr.shape == (3, 4)
    assert res.transmission_loss_db.dtype == np.float64
    assert res.reflection_coefficient.dtype == np.complex128
    for i in range(3):
        for j in range(4):
            one = tworay.two_ray(float(ht[i, 0]), float(hr[0, j]), 150.0, F_HZ, MEDIUM_DRY, "vertical")
            assert one.transmission_loss_db.shape == ()
            assert isinstance(one.transmission_loss_db, np.ndarray)
            assert one.transmission_loss_db == pytest.approx(res.transmission_loss_db[i, j], abs=1e-12)


def test_geometry_outputs():
    res = tworay.two_ray(3.0, 40.0, 100.0, F_HZ, MEDIUM_DRY, "horizontal")
    assert res.direct_length_m == pytest.approx(np.hypot(100, 37))
    assert res.reflected_length_m == pytest.approx(np.hypot(100, 43))
    assert res.grazing_angle_deg == pytest.approx(np.degrees(np.arctan(43 / 100)))
    assert res.reflection_coefficient == pytest.approx(
        tworay.reflection_coefficient(res.grazing_angle_deg, F_HZ, MEDIUM_DRY, "horizontal")
    )


def test_path_difference_precise_at_long_range():
    """r2 - r1 is formed without subtracting two nearly equal lengths. At 10 000 km with heights
    0.05 m and 2 m, r2 - r1 = 2e-8 m while r1 is 1e7 m; subtracting the lengths directly would
    err by about 2e-9 m, 10 percent, about 1 dB. The remaining 4e-6 dB is the conductor's own
    1 + Gamma, about 3e-14, against k (r2 - r1) = 6e-8."""
    loss = tworay.two_ray(0.05, 2.0, 1e7, F_HZ, CONDUCTOR, "horizontal").transmission_loss_db
    assert loss == pytest.approx(40 * np.log10(1e7) - 20 * np.log10(0.1), abs=1e-4)


def test_tag_on_the_ground_is_finite():
    res = tworay.two_ray(0.0, 50.0, 100.0, F_HZ, MEDIUM_DRY, "vertical")
    assert np.isfinite(res.transmission_loss_db)


@pytest.mark.parametrize(
    "args, name",
    [
        ((-0.1, 10, 100), "tx_height_agl_m"),
        ((0.1, -10, 100), "rx_height_agl_m"),
        ((0.1, 10, -100), "ground_distance_m"),
        ((0.1, 10, np.nan), "ground_distance_m"),
        ((5.0, 5.0, 0.0), "ground_distance_m"),
    ],
)
def test_two_ray_rejects_impossible_input(args, name):
    with pytest.raises(ValueError, match=name):
        tworay.two_ray(*args, F_HZ, MEDIUM_DRY, "vertical")


def test_two_ray_rejects_bad_frequency_and_polarization():
    with pytest.raises(ValueError, match="frequency_hz"):
        tworay.two_ray(1, 10, 100, -1.0, MEDIUM_DRY, "vertical")
    with pytest.raises(ValueError, match="polarization"):
        tworay.two_ray(1, 10, 100, F_HZ, MEDIUM_DRY, "v")


def test_speed_one_million_evaluations_under_one_second():
    n = 1_000_000
    rng = np.random.default_rng(1)
    ht = rng.uniform(0.01, 1.0, n)
    hr = rng.uniform(1.0, 120.0, n)
    d = rng.uniform(1.0, 500.0, n)
    tworay.two_ray(ht[:10], hr[:10], d[:10], F_HZ, MEDIUM_DRY, "vertical")  # warm-up
    t0 = time.perf_counter()
    tworay.two_ray(ht, hr, d, F_HZ, MEDIUM_DRY, "vertical")
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 1.0, f"{n} evaluations took {elapsed_s:.3f} s"
