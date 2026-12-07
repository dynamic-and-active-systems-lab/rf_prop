"""Received power for one tag and one drone position. Owned by the coordinator.

Combines the terrain profile, the two-ray model, the terrain model, the blend and the drone's
antenna into the median received signal power at the receiver's input (no shadowing or
fading; those are added later, in phase 3). The map generator and both simulators call this.

The rules followed here are in docs/INTERFACES.md section 6. In short:

- Near model: two-ray over a plane through the tag's ground point, tilted to the least-squares
  slope of the terrain between tag and drone, with the drone antenna's gain applied to each ray in
  its own direction. The tag is isotropic (DESIGN.md section 10).
- Far model: ITU-R P.1812 over the terrain profile, between isotropic antennas, minus the drone
  antenna's gain toward the tag along the straight line.
- A tag below 1 m: P.1812 is evaluated with the tag at 1 m, then corrected by the two-ray height
  gain between 1 m and the real height (INTERFACES section 6, rule 1).
- The site's clutter goes on the far model's profile only when the scenario asks
  (propagation.path_clutter, off by default); points whose height comes from a surface model
  (GLO-30) then get clutter height 0.
- Vegetation over the tag (TagSpec.cover) is a loss of its own, ITU-R P.833-10 equation (1)
  along the direct path to the drone (models/cover.py; INTERFACES section 6, rule 9).
- The two are blended by ground distance (models/blend.py). The far model is not evaluated where
  its weight is 0, nor with the drone straight above the tag.
- received_power_dbm = eirp_dbm - polarization_loss_db - blended_loss_db - tag_cover_loss_db
  - cable_loss_db.

For many evaluations at one site (a map), build one Link and call Link.received_power, so the
elevation data is opened once. The module-level received_power does that for a single call.
"""

from __future__ import annotations

import inspect
import logging
import math
from dataclasses import dataclass, field

import numpy as np

from . import antenna, cover, geometry, terrain, terrain_model, tworay
from .blend import blend_weight
from .scenario import PATTERN_NAMES, ScenarioSpec, TagSpec, elevation_order
from .types import Attitude, GeoPoint, GroundConstants, TerrainProfile

logger = logging.getLogger(__name__)

# ITU-R P.1812-8 is specified for terminal heights of 1 m and above (its section 1 and the
# reference implementation's input checks). See docs/INTERFACES.md section 6, rule 1.
TERRAIN_MODEL_MIN_HEIGHT_M = 1.0
# Py1812 refuses profiles with fewer than 5 points (report of task w1-3, item 3).
TERRAIN_MODEL_MIN_POINTS = 5
# Terrain profile spacing. Finer than GLO-30's 30 m so 1 m lidar is not undersampled (report of
# task w2-1, item 2); every profile also gets at least TERRAIN_MODEL_MIN_POINTS points.
PROFILE_SPACING_M = 10.0
# Below this ground distance the near model uses a level plane through the tag's ground (the
# drone is effectively overhead, and a profile needs two distinct points).
NEAR_PLANE_MIN_DISTANCE_M = 1.0


@dataclass
class LinkResult:
    """Everything that went into one received-power value, for the truth log and the maps.

    Losses are positive dB. near_loss_db and far_loss_db are both link losses: from an
    isotropic tag to the drone antenna's terminals, including the drone antenna's gain
    (docs/INTERFACES.md section 3). far_* values are NaN where the far model was not evaluated.
    """

    received_power_dbm: float
    ground_distance_m: float
    slant_range_m: float
    elevation_at_drone_deg: float
    azimuth_drone_to_tag_deg: float
    tag_ground_amsl_m: float
    rx_height_above_tag_ground_m: float
    rx_gain_direct_dbi: float
    near_loss_db: float
    far_loss_db: float
    far_basic_loss_db: float
    far_height_correction_db: float
    far_in_validity_range: bool
    blend_weight: float
    blended_loss_db: float
    polarization_loss_db: float
    cable_loss_db: float
    tag_cover_loss_db: float = 0.0
    elevation_sources: tuple[str, ...] = ()
    notes: dict = field(default_factory=dict)


class Link:
    """The link model for one scenario: elevation data, ground, antenna and settings, opened once."""

    def __init__(self, scenario: ScenarioSpec, dem: terrain.Dem | None = None):
        self.scenario = scenario
        site = scenario.site
        self.dem = dem if dem is not None else terrain.Dem.from_site(site, elevation_order(scenario))
        self._surface_sources = {s.name for s in site.elevation_sources if s.surface == "surface"}
        rx = scenario.receiver.antenna
        self._pattern = _pattern(rx.pattern)
        self._mount = rx.mount
        self._antenna_drop_m = rx.height_below_drone_m
        self._ground_cache: dict[float, GroundConstants] = {}
        self._axes_cache: dict = {}
        self._refractivity_kwargs = _refractivity_kwargs(scenario)

    # --- pieces ------------------------------------------------------------------------------

    def ground(self, frequency_hz: float) -> GroundConstants:
        site = self.scenario.site
        if site.ground is not None:
            return site.ground
        if frequency_hz not in self._ground_cache:
            self._ground_cache[frequency_hz] = tworay.ground_constants(site.ground_type, frequency_hz)
        return self._ground_cache[frequency_hz]

    def rx_gain_dbi(self, attitude: Attitude, east, north, up):
        """The drone antenna's gain toward ENU direction(s), dBi."""
        return _rx_gain_dbi(self._pattern, self._mount, attitude, east, north, up, self._axes_cache)

    # --- the link ------------------------------------------------------------------------------

    def received_power(self, tag: TagSpec, drone: GeoPoint, attitude: Attitude) -> LinkResult:
        """Median received power at the receiver input for one tag and one drone pose."""
        if drone.amsl_m is None:
            raise ValueError("drone.amsl_m is needed: the drone's height above mean sea level")
        sc = self.scenario
        prop = sc.propagation
        f_hz = tag.frequency_hz
        ground = self.ground(f_hz)

        tag_ground_m = float(self.dem.elevation_amsl_m(tag.position.lat_deg, tag.position.lon_deg))
        tag_point = GeoPoint(tag.position.lat_deg, tag.position.lon_deg, tag_ground_m + tag.height_agl_m)
        rx_point = GeoPoint(drone.lat_deg, drone.lon_deg, drone.amsl_m - self._antenna_drop_m)
        d_m = float(geometry.ground_distance_m(rx_point.lat_deg, rx_point.lon_deg, tag_point.lat_deg, tag_point.lon_deg))
        az_deg, el_deg, slant_m = (float(v) for v in geometry.look_angles(rx_point, tag_point))
        notes: dict = {}

        # Near model: two-ray over a plane through the tag's ground point, tilted to the
        # least-squares slope of the terrain between tag and drone (INTERFACES section 6, rule 6).
        # A least-squares straight line is how ITU-R P.1812 derives its smooth-Earth surface
        # (Annex 1, Attachment 1, section 5.6.1, as implemented in Py1812's smooth_earth_heights);
        # here the line is pinned to the tag's ground point because the tag sits on the ground.
        az_rad = math.radians(az_deg)
        slope_rad = 0.0
        if d_m >= NEAR_PLANE_MIN_DISTANCE_M:
            near_profile = terrain.terrain_profile(
                self.dem, tag.position.lat_deg, tag.position.lon_deg, rx_point.lat_deg, rx_point.lon_deg,
                spacing_m=_spacing(d_m),
            )
            x = near_profile.distance_m
            dz = near_profile.ground_amsl_m - tag_ground_m
            slope_rad = math.atan(float(np.dot(x, dz) / np.dot(x, x)))
        cos_a, sin_a = math.cos(slope_rad), math.sin(slope_rad)
        # The drone antenna in the plane's frame, origin at the tag's ground point: along the
        # plane (toward the drone) and perpendicular to it. The tag, h above its ground, sits at
        # (h sin a, h cos a); near() places it.
        rel_z_m = rx_point.amsl_m - tag_ground_m
        rx_h_plane_m = rel_z_m * cos_a - d_m * sin_a
        rx_x_plane_m = d_m * cos_a + rel_z_m * sin_a
        notes["near_plane_slope_deg"] = math.degrees(slope_rad)
        if rx_h_plane_m < 0:
            notes["near_rx_height_clamped_from_m"] = rx_h_plane_m
            rx_h_plane_m = 0.0
        slope_deg = math.degrees(slope_rad)

        def rx_amplitude(elev_plane_deg):
            # The two-ray model gives angles relative to the plane; the direction back toward
            # the tag runs downhill by the slope, so world elevation = plane elevation - slope.
            e = np.radians(np.asarray(elev_plane_deg, dtype=float) - slope_deg)
            g_dbi = self.rx_gain_dbi(attitude, math.sin(az_rad) * np.cos(e), math.cos(az_rad) * np.cos(e), np.sin(e))
            return 10.0 ** (np.asarray(g_dbi, dtype=float) / 20.0)

        def near(tag_h_m: float) -> float:
            t_h = tag_h_m * cos_a
            dist = rx_x_plane_m - tag_h_m * sin_a
            if abs(dist) < 1e-9 and abs(rx_h_plane_m - t_h) < 1e-9:
                raise ValueError("the drone antenna and the tag are at the same point")
            r = tworay.two_ray(t_h, rx_h_plane_m, abs(dist), f_hz, ground, tag.polarization, None, rx_amplitude)
            return float(r.transmission_loss_db)

        near_db = near(tag.height_agl_m)

        # Gain toward the tag along the straight line, for the far model.
        el_rad = math.radians(el_deg)
        g_direct_dbi = self.rx_gain_dbi(
            attitude, math.sin(az_rad) * math.cos(el_rad), math.cos(az_rad) * math.cos(el_rad), math.sin(el_rad)
        )

        w = float(blend_weight(d_m, prop.blend_start_m, prop.blend_end_m))
        far_db = far_basic_db = far_corr_db = float("nan")
        far_valid = False
        sources: tuple[str, ...] = ()
        if w > 0.0 and d_m > 0.0:
            far = self._far(tag, rx_point, d_m, f_hz, near, near_db)
            far_basic_db, far_corr_db, far_valid, sources, far_notes = far
            far_db = far_basic_db + far_corr_db - g_direct_dbi
            notes["far"] = far_notes

        if w > 0.0 and math.isnan(far_db):
            notes["far_unavailable"] = "far model not evaluated here; near model used alone"
            w_used = 0.0
        else:
            w_used = w
        # Same arithmetic as blend.blend_loss_db, written out so a missing far value can fall back.
        if w_used <= 0.0:
            blended_db = near_db
        elif w_used >= 1.0:
            blended_db = far_db
        else:
            blended_db = (1.0 - w_used) * near_db + w_used * far_db

        pol_db = tag.polarization_loss_max_db  # applied in full until phase 5 (DESIGN.md section 10)
        cable_db = sc.receiver.cable_loss_db
        # Loss in the tag's cover along the direct path; the tag sees the drone at minus the
        # drone's elevation angle (a flat earth over these distances).
        cover_db = cover.cover_loss_db(tag.cover, f_hz, tag.height_agl_m, -el_deg)
        p_dbm = tag.eirp_dbm - pol_db - blended_db - cover_db - cable_db
        return LinkResult(
            received_power_dbm=float(p_dbm),
            ground_distance_m=d_m,
            slant_range_m=slant_m,
            elevation_at_drone_deg=el_deg,
            azimuth_drone_to_tag_deg=az_deg,
            tag_ground_amsl_m=tag_ground_m,
            rx_height_above_tag_ground_m=rx_point.amsl_m - tag_ground_m,
            rx_gain_direct_dbi=g_direct_dbi,
            near_loss_db=near_db,
            far_loss_db=far_db,
            far_basic_loss_db=far_basic_db,
            far_height_correction_db=far_corr_db,
            far_in_validity_range=far_valid,
            blend_weight=w_used,
            blended_loss_db=float(blended_db),
            polarization_loss_db=pol_db,
            cable_loss_db=cable_db,
            tag_cover_loss_db=float(cover_db),
            elevation_sources=sources,
            notes=notes,
        )

    def _far(self, tag, rx_point, d_m, f_hz, near, near_db):
        """ITU-R P.1812 basic loss and the low-tag height correction (INTERFACES section 6)."""
        site = self.scenario.site
        prop = self.scenario.propagation
        profile = terrain.terrain_profile(
            self.dem, tag.position.lat_deg, tag.position.lon_deg, rx_point.lat_deg, rx_point.lon_deg,
            clutter=site.clutter if prop.path_clutter else None, spacing_m=_spacing(d_m),
        )
        profile = _zero_clutter_on_surface_points(profile, self._surface_sources)
        rx_agl_m = rx_point.amsl_m - float(profile.ground_amsl_m[-1])
        tag_eval_m = max(tag.height_agl_m, TERRAIN_MODEL_MIN_HEIGHT_M)
        sources = tuple(dict.fromkeys(profile.elevation_source or ()))
        notes = {"tag_height_evaluated_m": tag_eval_m, "rx_height_agl_m": rx_agl_m, "profile_points": len(profile.distance_m)}
        if rx_agl_m < TERRAIN_MODEL_MIN_HEIGHT_M:
            notes["skipped"] = "drone antenna less than 1 m above the ground below it"
            return float("nan"), float("nan"), False, sources, notes
        r = terrain_model.terrain_loss(
            profile, f_hz, tag_eval_m, rx_agl_m, tag.polarization,
            location_pct=prop.location_pct, time_pct=prop.time_pct, model=prop.terrain_model,
            **self._refractivity_kwargs,
        )
        corr_db = 0.0
        if tag.height_agl_m < TERRAIN_MODEL_MIN_HEIGHT_M:
            corr_db = near_db - near(TERRAIN_MODEL_MIN_HEIGHT_M)
        notes["terrain_model_notes"] = r.notes
        return float(r.basic_loss_db), float(corr_db), bool(r.in_validity_range), sources, notes


def received_power(scenario: ScenarioSpec, tag: TagSpec, drone: GeoPoint, attitude: Attitude) -> LinkResult:
    """Median received power (no shadowing or fading) at the receiver input, dBm.

    Opens the elevation data on every call; for many calls build one Link instead.
    """
    return Link(scenario).received_power(tag, drone, attitude)


# --- helpers ------------------------------------------------------------------------------------


def _pattern(name: str):
    if name in PATTERN_NAMES:
        return getattr(antenna, name)()
    from pathlib import Path

    return antenna.load_pattern_csv(Path(name))


def _spacing(d_m: float) -> float:
    return min(PROFILE_SPACING_M, d_m / (TERRAIN_MODEL_MIN_POINTS - 1))


def _rx_gain_dbi(pattern, mount: str, attitude: Attitude, east, north, up, axes_cache: dict | None = None):
    """Drone antenna gain toward ENU direction(s). Hanging antennas hang straight down (no swing yet)."""
    key = (mount, attitude)
    if axes_cache is not None and key in axes_cache:
        axes = axes_cache[key]
    else:
        axes = antenna.antenna_axes_enu(mount, attitude)
        if axes_cache is not None:
            axes_cache[key] = axes
    return antenna.gain_toward(pattern, axes, east, north, up)


def _zero_clutter_on_surface_points(profile: TerrainProfile, surface_sources: set[str]) -> TerrainProfile:
    """INTERFACES section 6, rule 3: a surface model already includes trees and buildings."""
    if profile.clutter_height_m is None or profile.elevation_source is None or not surface_sources:
        return profile
    on_surface = np.array([s in surface_sources for s in profile.elevation_source])
    if not on_surface.any():
        return profile
    heights = np.where(on_surface, 0.0, profile.clutter_height_m)
    return TerrainProfile(
        distance_m=profile.distance_m,
        ground_amsl_m=profile.ground_amsl_m,
        lat_deg=profile.lat_deg,
        lon_deg=profile.lon_deg,
        clutter_class=profile.clutter_class,
        clutter_height_m=heights,
        elevation_source=profile.elevation_source,
    )


def _refractivity_kwargs(scenario: ScenarioSpec) -> dict:
    """Site refractivity, passed to terrain_loss once it accepts it (task w1-3b)."""
    site = scenario.site
    params = inspect.signature(terrain_model.terrain_loss).parameters
    out = {}
    if site.refractivity_lapse_n_units_per_km is not None and "refractivity_lapse_n_units_per_km" in params:
        out["refractivity_lapse_n_units_per_km"] = site.refractivity_lapse_n_units_per_km
    if site.sea_level_refractivity_n_units is not None and "sea_level_refractivity_n_units" in params:
        out["sea_level_refractivity_n_units"] = site.sea_level_refractivity_n_units
    if (site.refractivity_lapse_n_units_per_km is not None) and not out:
        logger.info("site refractivity given but terrain_loss does not accept it yet; using reference values")
    return out

