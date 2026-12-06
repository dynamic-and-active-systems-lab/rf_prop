"""Elevation data and terrain profiles. Owned by task w1-1. Stub: signatures are the contract.

Elevation tiles are downloaded once and cached inside the site's folder (sites/<name>/dem/),
never inside the package. A site may instead point at a local elevation file, such as a
national lidar model.
"""

from __future__ import annotations

from pathlib import Path

from numpy.typing import ArrayLike

from .scenario import SiteSpec
from .types import ClutterSpec, FloatArray, TerrainProfile


def ensure_dem(site: SiteSpec) -> list[Path]:
    """Make sure elevation data covering the site's bounds is on disk. Returns the file paths.

    Downloads only what is missing. Raises with a clear message if a download fails.
    """
    raise NotImplementedError("task w1-1")


class Dem:
    """Ground elevation for one site, read from the cached files."""

    @classmethod
    def from_site(cls, site: SiteSpec) -> "Dem":
        """Open the site's elevation data, downloading it first if needed."""
        raise NotImplementedError("task w1-1")

    def elevation_amsl_m(self, lat_deg: ArrayLike, lon_deg: ArrayLike) -> FloatArray:
        """Ground height above mean sea level, meters, bilinear between grid posts.

        Raises ValueError for any point outside the data's coverage.
        """
        raise NotImplementedError("task w1-1")

    @property
    def resolution_m(self) -> float:
        """Approximate grid spacing of the data, meters."""
        raise NotImplementedError("task w1-1")


def terrain_profile(
    dem: Dem,
    tag_lat_deg: float,
    tag_lon_deg: float,
    drone_lat_deg: float,
    drone_lon_deg: float,
    clutter: ClutterSpec | None = None,
    spacing_m: float | None = None,
) -> TerrainProfile:
    """Ground along the geodesic from the tag (index 0) to the point under the drone (last index).

    spacing_m defaults to the elevation data's resolution. The two end points are always
    included. If clutter is given, every point gets that class and height.
    """
    raise NotImplementedError("task w1-1")
