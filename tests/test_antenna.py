"""Tests for uavrt_sim.models.antenna (task w1-4).

What each group checks, and against what:
- Closed-form patterns: peak gains against the textbook values (0, 1.76 and 2.15 dBi) and
  normalization by integrating each pattern over the sphere numerically (independent of the
  closed-form directivity constants in the module).
- Pattern files: a CSV written from the half-wave dipole formula and loaded back, compared with
  the formula between grid points; malformed files rejected.
- Mounting: the attitude convention of docs/INTERFACES.md section 2 (PX4: forward-right-down
  body, yaw then pitch then roll) checked through physical statements (nose up, right wing down,
  heading clockwise from north), plus the hanging-mount rules and swing.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from uavrt_sim.models import antenna
from uavrt_sim.models.types import Attitude

DATA = Path(__file__).parent / "data" / "antenna"
LEVEL = Attitude(roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0)


def enu_from_az_el(azimuth_deg, elevation_deg):
    """Unit ENU vector toward an azimuth (clockwise from north) and elevation."""
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    return np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)


class AngleProbe:
    """A pattern that records the theta and phi it was asked for and returns 0 dBi."""

    def __init__(self):
        self.theta_deg = None
        self.phi_deg = None

    def gain_dbi(self, theta_deg, phi_deg):
        self.theta_deg = np.asarray(theta_deg, dtype=float)
        self.phi_deg = np.asarray(phi_deg, dtype=float)
        return np.zeros(np.broadcast(self.theta_deg, self.phi_deg).shape)


def angles_toward(axes, azimuth_deg, elevation_deg):
    probe = AngleProbe()
    antenna.gain_toward(probe, axes, *enu_from_az_el(azimuth_deg, elevation_deg))
    return probe.theta_deg, probe.phi_deg


def angle_diff_deg(a, b):
    """Smallest signed difference a - b between two angles, degrees."""
    return (np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0


def write_pattern_csv(path, thetas, phis, gain_fn, frequency_hz="173.3e6", source="test pattern", extra_rows=()):
    lines = []
    if frequency_hz is not None:
        lines.append(f"# frequency_hz: {frequency_hz}")
    if source is not None:
        lines.append(f"# source: {source}")
    lines.append("theta_deg,phi_deg,gain_dbi")
    for t in thetas:
        for p in phis:
            lines.append(f"{t:g},{p:g},{float(gain_fn(t, p)):.6f}")
    lines.extend(extra_rows)
    path.write_text("\n".join(lines) + "\n")
    return path


def dipole_gain(t, p):
    return antenna.half_wave_dipole().gain_dbi(t, p)


GRID_THETA = np.arange(0.0, 180.0 + 1e-9, 5.0)
GRID_PHI = np.arange(0.0, 360.0, 5.0)


# ---------------------------------------------------------------------------------------------
# Closed-form patterns
# ---------------------------------------------------------------------------------------------

CLOSED_FORMS = {
    "isotropic": (antenna.isotropic, 0.0),
    "short_dipole": (antenna.short_dipole, 10 * math.log10(1.5)),  # 1.761 dBi
    "half_wave_dipole": (antenna.half_wave_dipole, 2.15),
}


def sphere_integral(pattern, n=2000):
    """Integral of the linear gain over the sphere by the midpoint rule in theta and phi."""
    dt, dp = math.pi / n, 2 * math.pi / 64
    theta = (np.arange(n) + 0.5) * dt
    phi = (np.arange(64) + 0.5) * dp
    t, p = np.meshgrid(np.degrees(theta), np.degrees(phi), indexing="ij")
    g = 10 ** (pattern.gain_dbi(t, p) / 10)
    return float(np.sum(g * np.sin(np.radians(t))) * dt * dp)


@pytest.mark.parametrize("name", CLOSED_FORMS)
def test_closed_form_integrates_to_4pi(name):
    factory, _ = CLOSED_FORMS[name]
    assert sphere_integral(factory()) == pytest.approx(4 * math.pi, rel=1e-3)


@pytest.mark.parametrize("name", CLOSED_FORMS)
def test_closed_form_peak_broadside(name):
    factory, peak_dbi = CLOSED_FORMS[name]
    g = factory().gain_dbi(90.0, np.arange(0, 360, 15.0))
    # 2.15 dBi is the textbook value to two decimals; 4/Cin(2 pi) gives 2.1509.
    np.testing.assert_allclose(g, peak_dbi, atol=0.005)
    theta = np.linspace(0, 180, 721)
    assert np.max(factory().gain_dbi(theta, 0.0)) == pytest.approx(peak_dbi, abs=0.005)


def test_half_wave_peak_matches_cin_by_quadrature():
    # The module's peak, 4 / Cin(2 pi), uses a power series for Cin. Here Cin(2 pi), the integral
    # of (1 - cos t) / t from 0 to 2 pi, is computed instead by Simpson's rule on 20001 points.
    t = np.linspace(0.0, 2 * math.pi, 20001)
    f = np.where(t == 0, 0.0, (1 - np.cos(t)) / np.where(t == 0, 1.0, t))
    h = t[1] - t[0]
    cin = h / 3 * (f[0] + f[-1] + 4 * f[1:-1:2].sum() + 2 * f[2:-1:2].sum())
    assert cin == pytest.approx(2.43765, abs=1e-5)
    peak_linear = 10 ** (float(antenna.half_wave_dipole().gain_dbi(90, 0)) / 10)
    assert peak_linear == pytest.approx(4 / cin, rel=1e-9)


@pytest.mark.parametrize("factory", [antenna.short_dipole, antenna.half_wave_dipole])
def test_dipole_nulls_on_axis_are_exact(factory):
    g = factory().gain_dbi(np.array([0.0, 180.0]), 0.0)
    assert np.all(np.isneginf(g))


def test_half_wave_known_point():
    # theta = 60 deg: cos(pi/2 * 0.5) / sin(60) = 0.70711 / 0.86603 = 0.81650, squared 0.66667,
    # times 1.64092 = 1.09395, which is 0.3900 dBi (hand calculation from the formula).
    assert float(antenna.half_wave_dipole().gain_dbi(60.0, 123.0)) == pytest.approx(0.3900, abs=1e-3)


def test_patterns_broadcast_and_return_float64():
    for factory, _ in CLOSED_FORMS.values():
        out = factory().gain_dbi(np.array([[10.0], [80.0]]), np.array([0.0, 90.0, 180.0]))
        assert out.shape == (2, 3) and out.dtype == np.float64
        assert np.asarray(factory().gain_dbi(45.0, 0.0)).shape == ()


@pytest.mark.parametrize("theta", [-1.0, 180.5, float("nan")])
def test_theta_out_of_range_rejected(theta):
    with pytest.raises(ValueError, match="theta_deg"):
        antenna.half_wave_dipole().gain_dbi(theta, 0.0)


# ---------------------------------------------------------------------------------------------
# Pattern files
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def dipole_csv(tmp_path):
    return write_pattern_csv(tmp_path / "dipole.csv", GRID_THETA, GRID_PHI, dipole_gain)


def test_csv_reproduces_dipole_away_from_nulls(dipole_csv):
    pattern = antenna.load_pattern_csv(dipole_csv)
    assert pattern.frequency_hz == 173.3e6
    assert pattern.source == "test pattern"
    # Off-grid points in both theta and phi. "Away from the nulls" here means at least 15 degrees
    # from the axis; nearer than that the 5-degree grid cannot follow the pattern to 0.1 dB.
    theta = np.linspace(15.0, 165.0, 301) + 0.37
    phi = np.linspace(0.0, 359.0, 301) + 1.3
    t, p = np.meshgrid(theta[theta <= 165], phi, indexing="ij")
    err = pattern.gain_dbi(t, p) - antenna.half_wave_dipole().gain_dbi(t, p)
    assert np.max(np.abs(err)) < 0.1


def test_csv_interpolation_error_near_nulls_is_bounded(dipole_csv):
    # Records the cost of interpolating in linear power next to a null: between 5 and 15 degrees
    # from the axis the error stays under 0.6 dB (measured 0.52 dB); inside 5 degrees, where the
    # table's neighbor is the exact null, the pattern is filled in by tens of dB.
    pattern = antenna.load_pattern_csv(dipole_csv)
    theta = np.linspace(5.0, 15.0, 201)
    err = pattern.gain_dbi(theta, 0.0) - antenna.half_wave_dipole().gain_dbi(theta, 0.0)
    assert np.max(np.abs(err)) < 0.6
    # Linear interpolation of this convex-up shape only fills in; 1e-5 dB allows for the file's
    # six-decimal rounding.
    assert np.all(err >= -1e-5)


def test_csv_exact_on_grid_points_and_poles(dipole_csv):
    pattern = antenna.load_pattern_csv(dipole_csv)
    t, p = np.meshgrid(GRID_THETA[1:-1], GRID_PHI, indexing="ij")
    np.testing.assert_allclose(pattern.gain_dbi(t, p), antenna.half_wave_dipole().gain_dbi(t, p), atol=1e-5)
    assert np.isneginf(pattern.gain_dbi(0.0, 33.0)) and np.isneginf(pattern.gain_dbi(180.0, 271.0))


def test_csv_phi_wraps_at_360(tmp_path):
    # A pattern that varies with phi: 0 dBi at phi 0, -10 dBi elsewhere (linear 1 and 0.1).
    path = write_pattern_csv(tmp_path / "phi.csv", GRID_THETA, np.arange(0.0, 360.0, 90.0), lambda t, p: 0.0 if p == 0 else -10.0)
    pattern = antenna.load_pattern_csv(path)
    # Halfway between phi 270 and phi 360 (= 0): linear mean of 0.1 and 1 is 0.55.
    assert float(pattern.gain_dbi(50.0, 315.0)) == pytest.approx(10 * math.log10(0.55), abs=1e-9)
    assert float(pattern.gain_dbi(50.0, 360.0)) == pytest.approx(0.0, abs=1e-9)
    assert float(pattern.gain_dbi(50.0, -45.0)) == pytest.approx(10 * math.log10(0.55), abs=1e-9)


def test_csv_rows_in_any_order(tmp_path, dipole_csv):
    lines = dipole_csv.read_text().splitlines()
    head, body = lines[:3], lines[3:]
    rng = np.random.default_rng(0)  # only shuffles test input rows
    shuffled = tmp_path / "shuffled.csv"
    shuffled.write_text("\n".join(head + [body[i] for i in rng.permutation(len(body))]) + "\n")
    a, b = antenna.load_pattern_csv(dipole_csv), antenna.load_pattern_csv(shuffled)
    np.testing.assert_array_equal(a.gain_table_dbi, b.gain_table_dbi)


def test_committed_example_file_matches_formula():
    pattern = antenna.load_pattern_csv(DATA / "half_wave_dipole_5deg.csv")
    t, p = np.meshgrid(GRID_THETA, GRID_PHI, indexing="ij")
    np.testing.assert_allclose(pattern.gain_table_dbi[1:-1], antenna.half_wave_dipole().gain_dbi(t, p)[1:-1], atol=1e-4)


@pytest.mark.parametrize(
    "case, kwargs, match",
    [
        ("missing theta", dict(thetas=GRID_THETA[:-1]), "theta_deg must run from 0 to 180"),
        ("missing one point", dict(drop_one=True), "grid incomplete"),
        ("uneven theta", dict(thetas=np.r_[0, 5, 15, np.arange(20, 181, 5)]), "theta_deg values are not evenly spaced"),
        ("uneven phi", dict(phis=np.r_[0, 10, 30, np.arange(40, 360, 10)]), "phi_deg values are not evenly spaced"),
        ("phi includes 360", dict(phis=np.arange(0, 361, 90.0)), "phi_deg must run from 0 up to but not including 360"),
        ("phi stops short", dict(phis=np.arange(0, 271, 90.0)[:-1]), "phi_deg must run from 0 up to"),
        ("single phi", dict(phis=np.array([0.0])), "phi_deg needs at least two"),
        ("no frequency", dict(frequency_hz=None), "frequency_hz"),
        ("no source", dict(source=None), "source"),
        ("bad frequency", dict(frequency_hz="-5"), "frequency_hz must be positive"),
        ("duplicate", dict(extra_rows=("90,0,2.15",)), "more than once"),
        ("nan gain", dict(extra_rows=("90,0,nan",), thetas=GRID_THETA, drop_point=(90.0, 0.0)), "NaN"),
    ],
)
def test_csv_bad_files_rejected(tmp_path, case, kwargs, match):
    thetas = kwargs.pop("thetas", GRID_THETA)
    phis = kwargs.pop("phis", GRID_PHI)
    drop_one = kwargs.pop("drop_one", False)
    drop_point = kwargs.pop("drop_point", None)
    path = write_pattern_csv(tmp_path / "bad.csv", thetas, phis, lambda t, p: 0.0, **kwargs)
    lines = path.read_text().splitlines()
    if drop_one:
        lines.pop(10)
    if drop_point is not None:
        lines.remove(f"{drop_point[0]:g},{drop_point[1]:g},0.000000")
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match=match):
        antenna.load_pattern_csv(path)


def test_csv_bad_header_rejected(tmp_path):
    path = tmp_path / "h.csv"
    path.write_text("# frequency_hz: 1e8\n# source: x\ntheta,phi,gain\n0,0,0\n")
    with pytest.raises(ValueError, match="header"):
        antenna.load_pattern_csv(path)


# ---------------------------------------------------------------------------------------------
# Mounting: shared checks
# ---------------------------------------------------------------------------------------------

ATTITUDES = [
    Attitude(0.0, 0.0, 0.0),
    Attitude(10.0, -20.0, 30.0),
    Attitude(-35.0, 15.0, 250.0),
    Attitude(5.0, 60.0, -90.0),
]


@pytest.mark.parametrize("mount", ["hanging", "body_fixed"])
@pytest.mark.parametrize("attitude", ATTITUDES)
def test_axes_are_a_right_handed_rotation(mount, attitude):
    axes = antenna.antenna_axes_enu(mount, attitude)
    assert axes.shape == (3, 3) and axes.dtype == np.float64
    np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-12)
    assert np.linalg.det(axes) == pytest.approx(1.0, abs=1e-12)


def test_bad_mount_arguments():
    with pytest.raises(ValueError, match="mount"):
        antenna.antenna_axes_enu("dangling", LEVEL)
    with pytest.raises(ValueError, match="swing"):
        antenna.antenna_axes_enu("body_fixed", LEVEL, swing_tilt_deg=5.0)
    with pytest.raises(ValueError, match="swing_tilt_deg"):
        antenna.antenna_axes_enu("hanging", LEVEL, swing_tilt_deg=-1.0)
    with pytest.raises(ValueError, match="swing_tilt_deg"):
        antenna.antenna_axes_enu("hanging", LEVEL, swing_tilt_deg=95.0)
    with pytest.raises(ValueError, match="yaw_deg"):
        antenna.antenna_axes_enu("hanging", Attitude(0.0, 0.0, float("nan")))


def test_gain_toward_rejects_zero_direction_and_bad_axes():
    axes = antenna.antenna_axes_enu("hanging", LEVEL)
    with pytest.raises(ValueError, match="zero length"):
        antenna.gain_toward(antenna.isotropic(), axes, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="3x3"):
        antenna.gain_toward(antenna.isotropic(), np.eye(2), 1.0, 0.0, 0.0)


def test_gain_toward_broadcasts_and_ignores_length():
    axes = antenna.antenna_axes_enu("hanging", Attitude(3.0, 4.0, 77.0))
    hw = antenna.half_wave_dipole()
    e, n, u = enu_from_az_el(np.array([[0.0], [120.0]]), np.array([-60.0, -30.0, 0.0, 20.0]))
    g1 = antenna.gain_toward(hw, axes, e, n, u)
    g2 = antenna.gain_toward(hw, axes, 50 * e, 50 * n, 50 * u)
    assert g1.shape == (2, 4) and g1.dtype == np.float64
    np.testing.assert_allclose(g1, g2, atol=1e-12)
    assert np.asarray(antenna.gain_toward(hw, axes, 1.0, 0.0, 0.0)).shape == ()


# ---------------------------------------------------------------------------------------------
# Hanging mount
# ---------------------------------------------------------------------------------------------


def test_hanging_null_straight_down_and_peak_horizontal():
    axes = antenna.antenna_axes_enu("hanging", Attitude(12.0, -8.0, 40.0))
    hw = antenna.half_wave_dipole()
    assert np.isneginf(antenna.gain_toward(hw, axes, 0.0, 0.0, -1.0))
    g = antenna.gain_toward(hw, axes, *enu_from_az_el(np.arange(0.0, 360.0, 30.0), 0.0))
    np.testing.assert_allclose(g, float(hw.gain_dbi(90.0, 0.0)), atol=1e-9)


def test_hanging_theta_is_90_plus_elevation():
    # docs/INTERFACES.md section 5: for a vertical hanging antenna, theta = 90 + elevation.
    elevation = np.linspace(-90.0, 90.0, 37)
    theta, _ = angles_toward(antenna.antenna_axes_enu("hanging", Attitude(0, 0, 123.0)), 200.0, elevation)
    np.testing.assert_allclose(theta, 90.0 + elevation, atol=1e-9)


def test_hanging_ignores_roll_and_pitch():
    reference = antenna.antenna_axes_enu("hanging", Attitude(0.0, 0.0, 70.0))
    for roll, pitch in [(20.0, 0.0), (0.0, -30.0), (-45.0, 25.0)]:
        np.testing.assert_array_equal(antenna.antenna_axes_enu("hanging", Attitude(roll, pitch, 70.0)), reference)


def test_hanging_yaw_changes_phi_only():
    azimuth = np.arange(0.0, 360.0, 20.0)
    elevation = np.linspace(-80.0, 40.0, azimuth.size)
    theta0, phi0 = angles_toward(antenna.antenna_axes_enu("hanging", LEVEL), azimuth, elevation)
    for yaw in [30.0, 135.0, -60.0]:
        theta, phi = angles_toward(antenna.antenna_axes_enu("hanging", Attitude(0.0, 0.0, yaw)), azimuth, elevation)
        np.testing.assert_allclose(theta, theta0, atol=1e-9)
        # +x is the nose and +y the right side with +z down, so phi is the azimuth measured
        # clockwise from the nose: turning the nose clockwise by yaw lowers phi by yaw.
        np.testing.assert_allclose(angle_diff_deg(phi, phi0 - yaw), 0.0, atol=1e-9)


def test_hanging_phi_reference_is_the_nose():
    # Heading east (yaw 90): a horizontal direction to the east is phi 0, south is phi 90 (the
    # drone's right side), north is phi 270.
    axes = antenna.antenna_axes_enu("hanging", Attitude(0.0, 0.0, 90.0))
    _, phi = angles_toward(axes, np.array([90.0, 180.0, 0.0]), -10.0)
    np.testing.assert_allclose(angle_diff_deg(phi, [0.0, 90.0, 270.0]), 0.0, atol=1e-9)


# ---------------------------------------------------------------------------------------------
# Body-fixed mount
# ---------------------------------------------------------------------------------------------


def test_body_fixed_level_heading_north():
    # Level, nose north: body forward = north, right = east, down = down.
    axes = antenna.antenna_axes_enu("body_fixed", LEVEL)
    np.testing.assert_allclose(axes, [[0, 1, 0], [1, 0, 0], [0, 0, -1]], atol=1e-12)


def test_body_fixed_yaw_is_clockwise_from_north():
    axes = antenna.antenna_axes_enu("body_fixed", Attitude(0.0, 0.0, 90.0))
    np.testing.assert_allclose(axes[:, 0], [1, 0, 0], atol=1e-12)  # nose east
    np.testing.assert_allclose(axes[:, 1], [0, -1, 0], atol=1e-12)  # right wing south


def test_body_fixed_pitch_tilts_pattern():
    # Nose up by 20 deg (heading north): body forward points north and 20 deg up, so body down
    # (the antenna's +z and the dipole's null) points north and 70 deg below the horizontal.
    axes = antenna.antenna_axes_enu("body_fixed", Attitude(0.0, 20.0, 0.0))
    np.testing.assert_allclose(axes[:, 0], enu_from_az_el(0.0, 20.0), atol=1e-12)
    np.testing.assert_allclose(axes[:, 2], enu_from_az_el(0.0, -70.0), atol=1e-12)
    theta, _ = angles_toward(axes, 0.0, -70.0)
    assert float(theta) == pytest.approx(0.0, abs=1e-6)
    # Straight down is then 20 deg off the axis, toward the tail (phi 180).
    theta, phi = angles_toward(axes, 0.0, -90.0)
    assert float(theta) == pytest.approx(20.0, abs=1e-9)
    assert float(angle_diff_deg(phi, 180.0)) == pytest.approx(0.0, abs=1e-9)
    hw = antenna.half_wave_dipole()
    assert float(antenna.gain_toward(hw, axes, 0.0, 0.0, -1.0)) == pytest.approx(float(hw.gain_dbi(20.0, 0.0)), abs=1e-9)


def test_body_fixed_roll_tilts_pattern():
    # Right wing down by 30 deg (heading north): the right wing points east and 30 deg down, and
    # body down swings toward the left (west), 60 deg below the horizontal.
    axes = antenna.antenna_axes_enu("body_fixed", Attitude(30.0, 0.0, 0.0))
    np.testing.assert_allclose(axes[:, 1], enu_from_az_el(90.0, -30.0), atol=1e-12)
    np.testing.assert_allclose(axes[:, 2], enu_from_az_el(270.0, -60.0), atol=1e-12)


def _rx(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def test_body_fixed_rotation_order_is_yaw_pitch_roll():
    # Yaw 90, then pitch 30 nose up, then roll 40: the nose points east and 30 deg up whatever
    # the roll (roll is applied last, about the nose). The other order would not hold the nose.
    axes = antenna.antenna_axes_enu("body_fixed", Attitude(40.0, 30.0, 90.0))
    np.testing.assert_allclose(axes[:, 0], enu_from_az_el(90.0, 30.0), atol=1e-12)
    # The right wing is horizontal (pointing south) before the roll. Rolling 40 deg about a nose
    # that is 30 deg up swings it toward body down, whose up component is -cos(30 deg), so its up
    # component becomes -sin(40 deg) cos(30 deg).
    assert axes[2, 1] == pytest.approx(-math.sin(math.radians(40.0)) * math.cos(math.radians(30.0)), abs=1e-12)
    # The other order (roll, then pitch, then yaw) would leave the nose at a different elevation.
    other = antenna._ENU_FROM_NED @ np.array(_rx(40.0) @ _ry(30.0) @ _rz(90.0))
    assert abs(other[2, 0] - axes[2, 0]) > 0.01


def test_body_fixed_matches_hanging_when_level():
    for yaw in [0.0, 47.0, 200.0]:
        att = Attitude(0.0, 0.0, yaw)
        np.testing.assert_allclose(antenna.antenna_axes_enu("body_fixed", att), antenna.antenna_axes_enu("hanging", att), atol=1e-12)


# ---------------------------------------------------------------------------------------------
# Swing
# ---------------------------------------------------------------------------------------------


def test_swing_ten_degrees_north_moves_null_north():
    hw = antenna.half_wave_dipole()
    axes = antenna.antenna_axes_enu("hanging", Attitude(0.0, 0.0, 65.0), swing_tilt_deg=10.0, swing_azimuth_deg=0.0)
    np.testing.assert_allclose(axes[:, 2], enu_from_az_el(0.0, -80.0), atol=1e-12)
    assert np.isneginf(antenna.gain_toward(hw, axes, *enu_from_az_el(0.0, -80.0)))
    theta, _ = angles_toward(axes, 0.0, -90.0)
    assert float(theta) == pytest.approx(10.0, abs=1e-9)
    # In the north-south plane, a direction's angle from the null is its angle from straight
    # down minus 10 deg on the north side and plus 10 deg on the south side.
    for el in [-70.0, -40.0, 0.0, 30.0]:
        theta, _ = angles_toward(axes, 0.0, el)
        assert float(theta) == pytest.approx(80.0 + el, abs=1e-9)
        theta, _ = angles_toward(axes, 180.0, el)
        assert float(theta) == pytest.approx(100.0 + el, abs=1e-9)


@pytest.mark.parametrize("swing_azimuth_deg", [0.0, 90.0, 225.0, 330.0])
@pytest.mark.parametrize("yaw_deg", [0.0, 100.0])
def test_swing_moves_null_toward_any_azimuth(swing_azimuth_deg, yaw_deg):
    axes = antenna.antenna_axes_enu("hanging", Attitude(0.0, 0.0, yaw_deg), swing_tilt_deg=25.0, swing_azimuth_deg=swing_azimuth_deg)
    np.testing.assert_allclose(axes[:, 2], enu_from_az_el(swing_azimuth_deg, -65.0), atol=1e-12)
    np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-12)


def test_swing_zero_tilt_is_unswung():
    att = Attitude(0.0, 0.0, 33.0)
    np.testing.assert_array_equal(
        antenna.antenna_axes_enu("hanging", att, swing_tilt_deg=0.0, swing_azimuth_deg=140.0), antenna.antenna_axes_enu("hanging", att)
    )


def test_swing_keeps_x_when_tilting_along_it():
    # Swinging toward the nose (azimuth = yaw) turns x about the right-side axis: x tips up
    # by the tilt angle and y (the right side) does not move.
    att = Attitude(0.0, 0.0, 30.0)
    axes0 = antenna.antenna_axes_enu("hanging", att)
    axes = antenna.antenna_axes_enu("hanging", att, swing_tilt_deg=15.0, swing_azimuth_deg=30.0)
    np.testing.assert_allclose(axes[:, 1], axes0[:, 1], atol=1e-12)
    np.testing.assert_allclose(axes[:, 0], enu_from_az_el(30.0, 15.0), atol=1e-12)
