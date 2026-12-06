"""Coordinates, distances and angles. Owned by task w1-1.

Conventions (docs/INTERFACES.md, "Frames and heights"):
- Positions are WGS84 latitude and longitude in degrees, heights in meters above mean sea level.
- The local frame is east-north-up (ENU), meters, with its origin at a GeoPoint (normally the
  site's reference point). Heights above mean sea level are treated as ellipsoidal heights for
  the ENU conversion; the geoid's slope across one site is far too small to matter.
- Azimuths are degrees clockwise from true north, 0 to 360. Elevation angles are degrees above
  the local horizontal at the observer, -90 to 90, along the straight line (no refraction).
- Distances on the ground are geodesics on the WGS84 ellipsoid.

How it is computed:
- Geodetic to earth-centered, earth-fixed (ECEF) coordinates and back use PROJ's "cart"
  conversion on the WGS84 ellipsoid (https://proj.org/operations/conversions/cart.html), through
  pyproj: a closed-form forward conversion and an exact inverse, not a flat-earth approximation.
- ECEF to ENU is the rotation of EPSG method 9836, "Geocentric/topocentric conversions", in
  IOGP Publication 373-7-2 (Geomatics Guidance Note 7, part 2), written out below.
- Geodesics use pyproj's Geod, which wraps Karney's algorithms (C. F. F. Karney, "Algorithms
  for geodesics", Journal of Geodesy 87, 43-55, 2013), accurate to about 15 nanometers.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from pyproj import Geod, Transformer

from .types import Attitude, FloatArray, GeoPoint

# WGS84 ellipsoid: a = 6378137 m, 1/f = 298.257223563 (NIMA TR8350.2, 3rd edition, chapter 3).
_GEOD = Geod(ellps="WGS84")
_TO_ECEF = Transformer.from_pipeline("+proj=cart +ellps=WGS84")


def _as_float(x: ArrayLike, name: str) -> FloatArray:
    a = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


def _check_lat(lat: FloatArray, name: str) -> None:
    if np.any(np.abs(lat) > 90.0):
        raise ValueError(f"{name} must be between -90 and 90 degrees")


def _ecef_to_enu_matrix(origin: GeoPoint) -> FloatArray:
    """Rows are the east, north and up unit vectors at the origin, expressed in ECEF.

    EPSG method 9836 (IOGP 373-7-2): U = -sin(lon) dX + cos(lon) dY,
    V = -sin(lat) cos(lon) dX - sin(lat) sin(lon) dY + cos(lat) dZ,
    W = cos(lat) cos(lon) dX + cos(lat) sin(lon) dY + sin(lat) dZ, with (U, V, W) east, north, up.
    """
    lat = np.radians(origin.lat_deg)
    lon = np.radians(origin.lon_deg)
    sl, cl = np.sin(lat), np.cos(lat)
    so, co = np.sin(lon), np.cos(lon)
    return np.array(
        [
            [-so, co, 0.0],
            [-sl * co, -sl * so, cl],
            [cl * co, cl * so, sl],
        ]
    )


def _origin_ecef(origin: GeoPoint) -> FloatArray:
    _check_lat(np.asarray(origin.lat_deg), "origin.lat_deg")
    h = 0.0 if origin.amsl_m is None else float(origin.amsl_m)
    return np.array(_TO_ECEF.transform(origin.lon_deg, origin.lat_deg, h))


def geodetic_to_enu(
    lat_deg: ArrayLike, lon_deg: ArrayLike, amsl_m: ArrayLike, origin: GeoPoint
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Convert positions to the local ENU frame. Returns (east_m, north_m, up_m).

    The origin's height is origin.amsl_m, or 0 if that is None.
    """
    lat = _as_float(lat_deg, "lat_deg")
    lon = _as_float(lon_deg, "lon_deg")
    h = _as_float(amsl_m, "amsl_m")
    _check_lat(lat, "lat_deg")
    lat, lon, h = np.broadcast_arrays(lat, lon, h)
    x, y, z = _TO_ECEF.transform(lon, lat, h)
    d = np.stack([np.asarray(x), np.asarray(y), np.asarray(z)], axis=-1) - _origin_ecef(origin)
    enu = d @ _ecef_to_enu_matrix(origin).T
    return (
        np.asarray(enu[..., 0], dtype=np.float64),
        np.asarray(enu[..., 1], dtype=np.float64),
        np.asarray(enu[..., 2], dtype=np.float64),
    )


def enu_to_geodetic(
    east_m: ArrayLike, north_m: ArrayLike, up_m: ArrayLike, origin: GeoPoint
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Inverse of geodetic_to_enu. Returns (lat_deg, lon_deg, amsl_m)."""
    e = _as_float(east_m, "east_m")
    n = _as_float(north_m, "north_m")
    u = _as_float(up_m, "up_m")
    e, n, u = np.broadcast_arrays(e, n, u)
    enu = np.stack([e, n, u], axis=-1)
    # The rotation is orthonormal, so its transpose is its inverse (EPSG method 9836, reverse).
    ecef = enu @ _ecef_to_enu_matrix(origin) + _origin_ecef(origin)
    lon, lat, h = _TO_ECEF.transform(ecef[..., 0], ecef[..., 1], ecef[..., 2], direction="INVERSE")
    return (
        np.asarray(lat, dtype=np.float64),
        np.asarray(lon, dtype=np.float64),
        np.asarray(h, dtype=np.float64),
    )


def _inverse(lat1_deg, lon1_deg, lat2_deg, lon2_deg) -> tuple[FloatArray, FloatArray]:
    """Karney's inverse geodesic problem on WGS84: (initial azimuth -180..180, distance)."""
    lat1 = _as_float(lat1_deg, "lat1_deg")
    lon1 = _as_float(lon1_deg, "lon1_deg")
    lat2 = _as_float(lat2_deg, "lat2_deg")
    lon2 = _as_float(lon2_deg, "lon2_deg")
    _check_lat(lat1, "lat1_deg")
    _check_lat(lat2, "lat2_deg")
    lat1, lon1, lat2, lon2 = np.broadcast_arrays(lat1, lon1, lat2, lon2)
    shape = lat1.shape
    az12, _az21, dist = _GEOD.inv(lon1.ravel(), lat1.ravel(), lon2.ravel(), lat2.ravel())
    return (
        np.asarray(az12, dtype=np.float64).reshape(shape),
        np.asarray(dist, dtype=np.float64).reshape(shape),
    )


def ground_distance_m(lat1_deg: ArrayLike, lon1_deg: ArrayLike, lat2_deg: ArrayLike, lon2_deg: ArrayLike) -> FloatArray:
    """Geodesic distance on the WGS84 ellipsoid, meters."""
    return _inverse(lat1_deg, lon1_deg, lat2_deg, lon2_deg)[1]


def azimuth_deg(lat1_deg: ArrayLike, lon1_deg: ArrayLike, lat2_deg: ArrayLike, lon2_deg: ArrayLike) -> FloatArray:
    """Initial geodesic azimuth from point 1 to point 2, degrees clockwise from true north, 0 to 360.

    Coincident points give 0 (Karney's convention for an undefined azimuth).
    """
    az = _inverse(lat1_deg, lon1_deg, lat2_deg, lon2_deg)[0]
    # Geod returns -180 to 180; the contract wants 0 up to, not including, 360.
    az = np.mod(az, 360.0)
    return np.asarray(np.where(az >= 360.0, 0.0, az), dtype=np.float64)


def look_angles(observer: GeoPoint, target: GeoPoint) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Straight-line direction from observer to target.

    Both points need amsl_m. Returns (azimuth_deg, elevation_deg, slant_range_m), with the
    angles measured in the observer's local ENU frame. Coincident points give 0, 0, 0.
    """
    if observer.amsl_m is None:
        raise ValueError("observer.amsl_m is needed for look angles")
    if target.amsl_m is None:
        raise ValueError("target.amsl_m is needed for look angles")
    e, n, u = geodetic_to_enu(target.lat_deg, target.lon_deg, target.amsl_m, observer)
    az = np.mod(np.degrees(np.arctan2(e, n)), 360.0)
    az = np.where(az >= 360.0, 0.0, az)
    el = np.degrees(np.arctan2(u, np.hypot(e, n)))
    rng = np.sqrt(e * e + n * n + u * u)
    return np.asarray(az, dtype=np.float64), np.asarray(el, dtype=np.float64), np.asarray(rng, dtype=np.float64)


# Columns are the ENU components of the north, east and down axes.
_NED_TO_ENU = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def body_to_enu(attitude: Attitude) -> FloatArray:
    """3x3 rotation matrix taking a vector in the body FRD frame to the local ENU frame.

    PX4's convention (docs/INTERFACES.md section 2) is the aerospace 3-2-1 (yaw, then pitch,
    then roll) sequence. The body to north-east-down (NED) matrix is R = Rz(yaw) Ry(pitch)
    Rx(roll), the matrix PX4's own math library builds from Euler angles
    (PX4-Autopilot, src/lib/matrix/matrix/Dcm.hpp, constructor Dcm(const Euler<Type> &euler)).
    The NED result is then reordered to ENU.
    """
    phi = np.radians(attitude.roll_deg)
    theta = np.radians(attitude.pitch_deg)
    psi = np.radians(attitude.yaw_deg)
    cf, sf = np.cos(phi), np.sin(phi)
    ct, st = np.cos(theta), np.sin(theta)
    cp, sp = np.cos(psi), np.sin(psi)
    rz = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cf, -sf], [0.0, sf, cf]])
    return np.asarray(_NED_TO_ENU @ rz @ ry @ rx, dtype=np.float64)
