"""Coordinates, distances and angles. Owned by task w1-1. Stub: signatures are the contract.

Conventions (docs/INTERFACES.md, "Frames and heights"):
- Positions are WGS84 latitude and longitude in degrees, heights in meters above mean sea level.
- The local frame is east-north-up (ENU), meters, with its origin at a GeoPoint (normally the
  site's reference point). Heights above mean sea level are treated as ellipsoidal heights for
  the ENU conversion; the geoid's slope across one site is far too small to matter.
- Azimuths are degrees clockwise from true north, 0 to 360. Elevation angles are degrees above
  the local horizontal at the observer, -90 to 90, along the straight line (no refraction).
- Distances on the ground are geodesics on the WGS84 ellipsoid.
"""

from __future__ import annotations

from numpy.typing import ArrayLike

from .types import Attitude, FloatArray, GeoPoint


def geodetic_to_enu(
    lat_deg: ArrayLike, lon_deg: ArrayLike, amsl_m: ArrayLike, origin: GeoPoint
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Convert positions to the local ENU frame. Returns (east_m, north_m, up_m)."""
    raise NotImplementedError("task w1-1")


def enu_to_geodetic(
    east_m: ArrayLike, north_m: ArrayLike, up_m: ArrayLike, origin: GeoPoint
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Inverse of geodetic_to_enu. Returns (lat_deg, lon_deg, amsl_m)."""
    raise NotImplementedError("task w1-1")


def ground_distance_m(lat1_deg: ArrayLike, lon1_deg: ArrayLike, lat2_deg: ArrayLike, lon2_deg: ArrayLike) -> FloatArray:
    """Geodesic distance on the WGS84 ellipsoid, meters."""
    raise NotImplementedError("task w1-1")


def azimuth_deg(lat1_deg: ArrayLike, lon1_deg: ArrayLike, lat2_deg: ArrayLike, lon2_deg: ArrayLike) -> FloatArray:
    """Initial geodesic azimuth from point 1 to point 2, degrees clockwise from true north, 0 to 360."""
    raise NotImplementedError("task w1-1")


def look_angles(observer: GeoPoint, target: GeoPoint) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Straight-line direction from observer to target.

    Both points need amsl_m. Returns (azimuth_deg, elevation_deg, slant_range_m), with the
    angles measured in the observer's local ENU frame.
    """
    raise NotImplementedError("task w1-1")


def body_to_enu(attitude: Attitude) -> FloatArray:
    """3x3 rotation matrix taking a vector in the body FRD frame to the local ENU frame."""
    raise NotImplementedError("task w1-1")
