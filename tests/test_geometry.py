"""Tests for models/geometry.py: ENU conversion, geodesics, look angles and attitude."""

from pathlib import Path

import numpy as np
import pytest
from pyproj import Transformer

from uavrt_sim.models import geometry
from uavrt_sim.models.types import Attitude, GeoPoint

DATA = Path(__file__).parent / "data" / "geometry"

# Origins at the two example sites and one far north, where meridians converge fastest.
ORIGINS = [
    GeoPoint(54.43, -2.96, 150.0),  # Cumbria
    GeoPoint(-36.87, 175.19, 20.0),  # Ponui Island
    GeoPoint(78.2, 15.6, 0.0),  # Svalbard
]


# --- ENU -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("origin", ORIGINS, ids=["cumbria", "ponui", "svalbard"])
def test_enu_round_trip_within_a_millimeter_over_20_km(origin):
    e, n, u = np.meshgrid(np.linspace(-10e3, 10e3, 21), np.linspace(-10e3, 10e3, 21), [-200.0, 0.0, 500.0, 3000.0])
    lat, lon, h = geometry.enu_to_geodetic(e, n, u, origin)
    e2, n2, u2 = geometry.geodetic_to_enu(lat, lon, h, origin)
    err = np.sqrt((e2 - e) ** 2 + (n2 - n) ** 2 + (u2 - u) ** 2)
    assert err.max() < 1e-3

    # And the other way round, starting from geodetic coordinates on a grid.
    dlat = 10e3 / 111e3
    dlon = dlat / np.cos(np.radians(origin.lat_deg))
    lat0, lon0, h0 = np.meshgrid(
        origin.lat_deg + np.linspace(-dlat, dlat, 15), origin.lon_deg + np.linspace(-dlon, dlon, 15), [0.0, 1000.0]
    )
    e, n, u = geometry.geodetic_to_enu(lat0, lon0, h0, origin)
    lat1, lon1, h1 = geometry.enu_to_geodetic(e, n, u, origin)
    horizontal_err_m = geometry.ground_distance_m(lat0, lon0, lat1, lon1)
    assert horizontal_err_m.max() < 1e-3
    assert np.abs(h1 - h0).max() < 1e-3


@pytest.mark.parametrize("origin", ORIGINS, ids=["cumbria", "ponui", "svalbard"])
def test_enu_matches_proj_topocentric(origin):
    """Independent check: PROJ's own topocentric conversion (EPSG method 9836)."""
    proj = Transformer.from_pipeline(
        "+proj=pipeline +step +proj=cart +ellps=WGS84 "
        f"+step +proj=topocentric +ellps=WGS84 +lat_0={origin.lat_deg} +lon_0={origin.lon_deg} +h_0={origin.amsl_m}"
    )
    lat = origin.lat_deg + np.array([-0.09, 0.0, 0.05, 0.09])
    lon = origin.lon_deg + np.array([0.12, -0.1, 0.0, 0.07])
    h = np.array([0.0, 250.0, 1200.0, -30.0])
    e, n, u = geometry.geodetic_to_enu(lat, lon, h, origin)
    pe, pn, pu = proj.transform(lon, lat, h)
    np.testing.assert_allclose(e, pe, atol=1e-6)
    np.testing.assert_allclose(n, pn, atol=1e-6)
    np.testing.assert_allclose(u, pu, atol=1e-6)


def test_enu_is_not_flat_earth():
    """10 km east at the same ellipsoidal height lies below the tangent plane by about
    d**2 / (2 R), with R the prime-vertical radius of curvature: about 7.8 m."""
    origin = GeoPoint(0.0, 0.0, 0.0)
    lat, lon, _ = geometry.enu_to_geodetic(10e3, 0.0, 0.0, origin)
    _, _, u = geometry.geodetic_to_enu(lat, lon, 0.0, origin)
    assert u == pytest.approx(-(10e3**2) / (2 * 6378137.0), abs=0.01)


def test_enu_origin_and_straight_up():
    o = ORIGINS[0]
    e, n, u = geometry.geodetic_to_enu(o.lat_deg, o.lon_deg, o.amsl_m + 100.0, o)
    assert (float(e), float(n), float(u)) == pytest.approx((0.0, 0.0, 100.0), abs=1e-6)
    lat, lon, h = geometry.enu_to_geodetic(0.0, 0.0, 0.0, o)
    assert (float(lat), float(lon), float(h)) == pytest.approx((o.lat_deg, o.lon_deg, o.amsl_m), abs=1e-9)


def test_enu_scalar_and_broadcast_shapes():
    o = ORIGINS[0]
    e, n, u = geometry.geodetic_to_enu(54.44, -2.95, 100.0, o)
    assert e.shape == n.shape == u.shape == ()
    assert e.dtype == np.float64
    e, n, u = geometry.geodetic_to_enu(np.array([54.44, 54.45]), -2.95, 100.0, o)
    assert e.shape == (2,)


def test_bad_latitude_raises():
    with pytest.raises(ValueError, match="lat_deg"):
        geometry.geodetic_to_enu(91.0, 0.0, 0.0, ORIGINS[0])
    with pytest.raises(ValueError, match="lat2_deg"):
        geometry.ground_distance_m(0.0, 0.0, -95.0, 0.0)


# --- Geodesics -----------------------------------------------------------------------------------


def _geodtest():
    return np.loadtxt(DATA / "GeodTest-short-every50th.dat")


@pytest.mark.reference
def test_geodesic_distance_against_karney_test_set():
    """Inverse problem against Karney's GeodTest set (tests/data/geometry/SOURCE.md)."""
    d = _geodtest()
    lat1, lon1, azi1, lat2, lon2, _azi2, s12 = d[:, :7].T
    s = geometry.ground_distance_m(lat1, lon1, lat2, lon2)
    # Karney (2013) gives a round-off error of about 15 nm for the inverse problem in doubles.
    np.testing.assert_allclose(s, s12, rtol=0, atol=1e-6)


@pytest.mark.reference
def test_geodesic_azimuth_against_karney_test_set():
    d = _geodtest()
    lat1, lon1, azi1, lat2, lon2, _azi2, s12 = d[:, :7].T
    az = geometry.azimuth_deg(lat1, lon1, lat2, lon2)
    assert np.all((az >= 0) & (az < 360))
    diff = np.abs((az - azi1 + 180.0) % 360.0 - 180.0)
    # Lines 1 to 160 of this subset (random, nearly antipodal, short, near a pole, opposite
    # poles, nearly meridional, nearly equatorial): measured worst case 1.1e-9 degrees.
    assert diff[:160].max() < 1e-8
    # Lines 161 to 200 are geodesics through or ending near a vertex (the point of highest
    # latitude, where the azimuth is 90 degrees). There the azimuth found from two end points is
    # ill-conditioned, and the measured worst case is 4.0e-5 degrees. Distances in these blocks
    # still agree to 1e-6 m (test above), so this is a property of the problem, not an error
    # that matters for a path.
    assert diff[160:].max() < 1e-4


def test_azimuth_cardinal_directions():
    assert float(geometry.azimuth_deg(54.0, -3.0, 54.1, -3.0)) == pytest.approx(0.0, abs=1e-9)
    assert float(geometry.azimuth_deg(54.0, -3.0, 53.9, -3.0)) == pytest.approx(180.0, abs=1e-9)
    assert float(geometry.azimuth_deg(0.0, 10.0, 0.0, 10.1)) == pytest.approx(90.0, abs=1e-9)
    assert float(geometry.azimuth_deg(0.0, 10.0, 0.0, 9.9)) == pytest.approx(270.0, abs=1e-9)


# --- Look angles ---------------------------------------------------------------------------------


def test_look_angles():
    obs = GeoPoint(54.43, -2.96, 100.0)
    lat, lon, h = geometry.enu_to_geodetic(0.0, 0.0, 120.0, obs)
    az, el, r = geometry.look_angles(obs, GeoPoint(float(lat), float(lon), float(h)))
    assert float(el) == pytest.approx(90.0, abs=1e-6)
    assert float(r) == pytest.approx(120.0, abs=1e-6)

    lat, lon, h = geometry.enu_to_geodetic(300.0, 400.0, -50.0, obs)
    az, el, r = geometry.look_angles(obs, GeoPoint(float(lat), float(lon), float(h)))
    assert float(az) == pytest.approx(np.degrees(np.arctan2(300.0, 400.0)), abs=1e-7)
    assert float(el) == pytest.approx(np.degrees(np.arctan2(-50.0, 500.0)), abs=1e-7)
    assert float(r) == pytest.approx(np.sqrt(500.0**2 + 50.0**2), abs=1e-6)

    # Due west gives 270, not -90.
    lat, lon, h = geometry.enu_to_geodetic(-1000.0, 0.0, 0.0, obs)
    az, _, _ = geometry.look_angles(obs, GeoPoint(float(lat), float(lon), float(h)))
    assert float(az) == pytest.approx(270.0, abs=1e-7)


def test_look_angles_need_heights():
    with pytest.raises(ValueError, match="observer.amsl_m"):
        geometry.look_angles(GeoPoint(0.0, 0.0), GeoPoint(0.0, 0.1, 0.0))
    with pytest.raises(ValueError, match="target.amsl_m"):
        geometry.look_angles(GeoPoint(0.0, 0.0, 0.0), GeoPoint(0.0, 0.1))


# --- Attitude ------------------------------------------------------------------------------------

FORWARD, RIGHT, DOWN = np.eye(3)


def test_level_north_is_identity_up_to_axis_order():
    r = geometry.body_to_enu(Attitude(0.0, 0.0, 0.0))
    np.testing.assert_allclose(r @ FORWARD, [0, 1, 0], atol=1e-12)  # north
    np.testing.assert_allclose(r @ RIGHT, [1, 0, 0], atol=1e-12)  # east
    np.testing.assert_allclose(r @ DOWN, [0, 0, -1], atol=1e-12)


def test_yaw_90_turns_forward_east():
    r = geometry.body_to_enu(Attitude(0.0, 0.0, 90.0))
    np.testing.assert_allclose(r @ FORWARD, [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(r @ RIGHT, [0, -1, 0], atol=1e-12)  # right wing points south


def test_pitch_up_raises_forward():
    r = geometry.body_to_enu(Attitude(0.0, 20.0, 0.0))
    f = r @ FORWARD
    assert f[2] == pytest.approx(np.sin(np.radians(20.0)))
    assert f[1] == pytest.approx(np.cos(np.radians(20.0)))


def test_roll_right_turns_right_toward_down():
    r = geometry.body_to_enu(Attitude(15.0, 0.0, 0.0))
    right = r @ RIGHT
    assert right[2] == pytest.approx(-np.sin(np.radians(15.0)))  # up component negative
    np.testing.assert_allclose(r @ FORWARD, [0, 1, 0], atol=1e-12)


def test_rotation_order_is_yaw_then_pitch_then_roll():
    """Yaw 90 then pitch 30: forward points east and 30 degrees up. Roll then moves only the
    right and down axes. In the other order (pitch first, then yaw about the tilted axis)
    the forward axis would not stay in the east-up plane."""
    r = geometry.body_to_enu(Attitude(40.0, 30.0, 90.0))
    np.testing.assert_allclose(r @ FORWARD, [np.cos(np.radians(30)), 0, np.sin(np.radians(30))], atol=1e-12)


@pytest.mark.parametrize("att", [Attitude(10, -20, 33), Attitude(-170, 80, 359), Attitude(5, 5, -45)])
def test_rotation_is_proper(att):
    r = geometry.body_to_enu(att)
    np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(r) == pytest.approx(1.0)
