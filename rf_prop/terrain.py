"""Elevation data and terrain profiles. Owned by task w1-1. Stub: signatures are the contract.

A site offers one or more elevation sources (scenario.ElevationSource): Copernicus GLO-30,
downloaded on demand, and any local files such as national lidar models. The caller picks which
to use and in what priority order; each point takes its height from the first chosen source that
covers it. All heights are converted to EGM2008 when read (docs/INTERFACES.md section 2).
Downloaded tiles are cached inside the site's folder (sites/<name>/dem/), never inside the package.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from numpy.typing import ArrayLike

from .scenario import SiteSpec
from .types import ClutterSpec, FloatArray, TerrainProfile


def ensure_dem(site: SiteSpec, source_names: Sequence[str]) -> list[Path]:
    """Make sure the chosen sources' data covering the site's bounds is on disk. Returns the paths.

    Downloads only what is missing, for sources that are downloadable. Raises with a clear message
    if a download fails or a local file is missing.
    """
    raise NotImplementedError("task w1-1")


class Dem:
    """Ground elevation for one site from a chosen, ordered list of its elevation sources."""

    @classmethod
    def from_site(cls, site: SiteSpec, source_names: Sequence[str]) -> "Dem":
        """Open the named sources, in priority order, downloading first if needed.

        Callers normally pass scenario.elevation_order(scenario).
        """
        raise NotImplementedError("task w1-1")

    def elevation_amsl_m(self, lat_deg: ArrayLike, lon_deg: ArrayLike) -> FloatArray:
        """Ground height above mean sea level (EGM2008), meters, bilinear between grid posts,
        from the first source covering each point.

        Raises ValueError for any point no chosen source covers.
        """
        raise NotImplementedError("task w1-1")

    def source_name(self, lat_deg: ArrayLike, lon_deg: ArrayLike) -> list[str]:
        """Which source each point's height comes from (its ElevationSource.name)."""
        raise NotImplementedError("task w1-1")

    @property
    def resolution_m(self) -> float:
        """Approximate grid spacing of the coarsest chosen source, meters."""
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
    included. If clutter is given, every point gets that class and height. Each point's
    elevation_source records which source its height came from.
    """
    raise NotImplementedError("task w1-1")
