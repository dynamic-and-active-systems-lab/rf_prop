"""Received power for one transmitter and one receiver position.

Combines the terrain profile, the two-ray model, the terrain model, the blend and the receiving
antenna into the median received signal power at the receiver's input (no shadowing or
fading). The transmitter is near the ground; the receiver is on an airborne platform.

The rules followed here are in docs/INTERFACES.md section 6. In short:

- Near model: two-ray over a plane through the transmitter's ground point, tilted to the
  least-squares slope of the terrain between transmitter and receiver, with the receiving
  antenna's gain applied to each ray in its own direction. The transmitter is isotropic.
- Far model: ITU-R P.1812 over the terrain profile, between isotropic antennas, minus the
  receiving antenna's gain toward the transmitter along the straight line.
- A transmitter below 1 m: P.1812 is evaluated with it at 1 m, then corrected by the two-ray
  height gain between 1 m and the real height (INTERFACES section 6, rule 1).
- The site's clutter goes on the far model's profile only when the scenario asks
  (propagation.path_clutter, off by default); points whose height comes from a surface model
  (GLO-30) then get clutter height 0.
- Vegetation over the transmitter (TransmitterSpec.cover) is a loss of its own, ITU-R P.833-10
  equation (1) along the direct path to the receiver (cover.py; INTERFACES section 6, rule 9).
- The two are blended by ground distance (blend.py). The far model is not evaluated where its
  weight is 0, nor with the receiver straight above the transmitter.
- received_power_dbm = eirp_dbm - polarization_loss_db - blended_loss_db - tx_cover_loss_db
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
from .scenario import PATTERN_NAMES, ScenarioSpec, TransmitterSpec, elevation_order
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
# Below this ground distance the near model uses a level plane through the transmitter's ground (the
# receiver is effectively overhead, and a profile needs two distinct points).
NEAR_PLANE_MIN_DISTANCE_M = 1.0


@dataclass
class LinkResult:
    """Everything that went into one received-power value, for the truth log and the maps.

    Losses are positive dB. near_loss_db and far_loss_db are both link losses: from an
    isotropic transmitter to the receiving antenna's terminals, including the receiving antenna's gain
    (docs/INTERFACES.md section 3). far_* values are NaN where the far model was not evaluated.
    """

    received_power_dbm: float
    ground_distance_m: float
    slant_range_m: float
    elevation_at_rx_deg: float
    azimuth_rx_to_tx_deg: float
    tx_ground_amsl_m: float
    rx_height_above_tx_ground_m: float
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
    tx_cover_loss_db: float = 0.0
    elevation_sources: tuple[str, ...] = ()
    notes: dict = field(default_factory=dict)
    # Shadowing and fast fading at the platform's reported position (docs/INTERFACES.md section 13),
    # positive dB losses. Filled by Link.faded_power; 0.0 from received_power or with fading off.
    shadowing_db: float = 0.0
    fading_db: float = 0.0

    @property
    def faded_power_dbm(self) -> float:
        """The received power with shadowing and fast fading: received_power_dbm stays the median."""
        return self.received_power_dbm - self.shadowing_db - self.fading_db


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
        self._antenna_drop_m = rx.height_below_platform_m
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
        """The receiving antenna's gain toward ENU direction(s), dBi."""
        return _rx_gain_dbi(self._pattern, self._mount, attitude, east, north, up, self._axes_cache)

    # --- the link ------------------------------------------------------------------------------

    def received_power(self, transmitter: TransmitterSpec, platform: GeoPoint, attitude: Attitude) -> LinkResult:
        """Median received power at the receiver input for one transmitter and one platform pose.

        platform: the receiving platform's reported position, with its height above mean sea
        level (EGM2008); the antenna's feed is antenna.height_below_platform_m below it.
        attitude: the platform's roll, pitch and yaw (docs/INTERFACES.md section 2).
        """
        tx = transmitter
        if platform.amsl_m is None:
            raise ValueError("platform.amsl_m is needed: the platform's height above mean sea level")
        sc = self.scenario
        prop = sc.propagation
        f_hz = tx.frequency_hz
        ground = self.ground(f_hz)

        tx_ground_m = float(self.dem.elevation_amsl_m(tx.position.lat_deg, tx.position.lon_deg))
        tx_point = GeoPoint(tx.position.lat_deg, tx.position.lon_deg, tx_ground_m + tx.height_agl_m)
        rx_point = GeoPoint(platform.lat_deg, platform.lon_deg, platform.amsl_m - self._antenna_drop_m)
        d_m = float(geometry.ground_distance_m(rx_point.lat_deg, rx_point.lon_deg, tx_point.lat_deg, tx_point.lon_deg))
        az_deg, el_deg, slant_m = (float(v) for v in geometry.look_angles(rx_point, tx_point))
        notes: dict = {}

        # Near model: two-ray over a plane through the transmitter's ground point, tilted to the
        # least-squares slope of the terrain between transmitter and receiver (INTERFACES section 6, rule 6).
        # A least-squares straight line is how ITU-R P.1812 derives its smooth-Earth surface
        # (Annex 1, Attachment 1, section 5.6.1, as implemented in Py1812's smooth_earth_heights);
        # here the line is pinned to the transmitter's ground point because the transmitter sits on the ground.
        az_rad = math.radians(az_deg)
        slope_rad = 0.0
        if d_m >= NEAR_PLANE_MIN_DISTANCE_M:
            near_profile = terrain.terrain_profile(
                self.dem, tx.position.lat_deg, tx.position.lon_deg, rx_point.lat_deg, rx_point.lon_deg,
                spacing_m=_spacing(d_m),
            )
            x = near_profile.distance_m
            dz = near_profile.ground_amsl_m - tx_ground_m
            slope_rad = math.atan(float(np.dot(x, dz) / np.dot(x, x)))
        cos_a, sin_a = math.cos(slope_rad), math.sin(slope_rad)
        # The receiving antenna in the plane's frame, origin at the transmitter's ground point: along the
        # plane (toward the receiver) and perpendicular to it. The transmitter, h above its ground, sits at
        # (h sin a, h cos a); near() places it.
        rel_z_m = rx_point.amsl_m - tx_ground_m
        rx_h_plane_m = rel_z_m * cos_a - d_m * sin_a
        rx_x_plane_m = d_m * cos_a + rel_z_m * sin_a
        notes["near_plane_slope_deg"] = math.degrees(slope_rad)
        if rx_h_plane_m < 0:
            notes["near_rx_height_clamped_from_m"] = rx_h_plane_m
            rx_h_plane_m = 0.0
        slope_deg = math.degrees(slope_rad)

        def rx_amplitude(elev_plane_deg):
            # The two-ray model gives angles relative to the plane; the direction back toward
            # the transmitter runs downhill by the slope, so world elevation = plane elevation - slope.
            e = np.radians(np.asarray(elev_plane_deg, dtype=float) - slope_deg)
            g_dbi = self.rx_gain_dbi(attitude, math.sin(az_rad) * np.cos(e), math.cos(az_rad) * np.cos(e), np.sin(e))
            return 10.0 ** (np.asarray(g_dbi, dtype=float) / 20.0)

        def near(tx_h_m: float) -> float:
            t_h = tx_h_m * cos_a
            dist = rx_x_plane_m - tx_h_m * sin_a
            if abs(dist) < 1e-9 and abs(rx_h_plane_m - t_h) < 1e-9:
                raise ValueError("the receiving antenna and the transmitter are at the same point")
            r = tworay.two_ray(t_h, rx_h_plane_m, abs(dist), f_hz, ground, tx.polarization, None, rx_amplitude)
            return float(r.transmission_loss_db)

        near_db = near(tx.height_agl_m)

        # Gain toward the transmitter along the straight line, for the far model.
        el_rad = math.radians(el_deg)
        g_direct_dbi = self.rx_gain_dbi(
            attitude, math.sin(az_rad) * math.cos(el_rad), math.cos(az_rad) * math.cos(el_rad), math.sin(el_rad)
        )

        w = float(blend_weight(d_m, prop.blend_start_m, prop.blend_end_m))
        far_db = far_basic_db = far_corr_db = float("nan")
        far_valid = False
        sources: tuple[str, ...] = ()
        if w > 0.0 and d_m > 0.0:
            far = self._far(tx, rx_point, d_m, f_hz, near, near_db)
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

        pol_db = tx.polarization_loss_max_db  # applied in full until phase 5 (DESIGN.md section 10)
        cable_db = sc.receiver.cable_loss_db
        # Loss in the transmitter's cover along the direct path; the transmitter sees the receiver at minus the
        # receiver's elevation angle (a flat earth over these distances).
        cover_db = cover.cover_loss_db(tx.cover, f_hz, tx.height_agl_m, -el_deg)
        p_dbm = tx.eirp_dbm - pol_db - blended_db - cover_db - cable_db
        return LinkResult(
            received_power_dbm=float(p_dbm),
            ground_distance_m=d_m,
            slant_range_m=slant_m,
            elevation_at_rx_deg=el_deg,
            azimuth_rx_to_tx_deg=az_deg,
            tx_ground_amsl_m=tx_ground_m,
            rx_height_above_tx_ground_m=rx_point.amsl_m - tx_ground_m,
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
            tx_cover_loss_db=float(cover_db),
            elevation_sources=sources,
            notes=notes,
        )

    def faded_power(self, transmitter: TransmitterSpec, platform: GeoPoint, attitude: Attitude) -> LinkResult:
        """received_power, plus shadowing and fast fading at the platform's reported position.

        received_power_dbm stays the median; shadowing_db and fading_db are filled (0.0 when the
        scenario's fading is not enabled) and faded_power_dbm combines them (docs/INTERFACES.md
        section 13). The fields are built from the scenario's seed on the first call.
        """
        from .fading import FadingField  # imported here so link.py's other lines stay as they were

        result = self.received_power(transmitter, platform, attitude)
        fields = self.__dict__.get("_fading_field")
        if fields is None:
            fields = self._fading_field = FadingField(self.scenario)
        if fields.enabled:
            tid = transmitter.id
            result.shadowing_db = float(fields.shadowing_db(tid, platform.lat_deg, platform.lon_deg))
            result.fading_db = float(fields.fast_fading_db(tid, platform.lat_deg, platform.lon_deg, platform.amsl_m))
        return result

    def _far(self, tx, rx_point, d_m, f_hz, near, near_db):
        """ITU-R P.1812 basic loss and the low-transmitter height correction (INTERFACES section 6)."""
        site = self.scenario.site
        prop = self.scenario.propagation
        profile = terrain.terrain_profile(
            self.dem, tx.position.lat_deg, tx.position.lon_deg, rx_point.lat_deg, rx_point.lon_deg,
            clutter=site.clutter if prop.path_clutter else None, spacing_m=_spacing(d_m),
        )
        profile = _zero_clutter_on_surface_points(profile, self._surface_sources)
        rx_agl_m = rx_point.amsl_m - float(profile.ground_amsl_m[-1])
        tx_eval_m = max(tx.height_agl_m, TERRAIN_MODEL_MIN_HEIGHT_M)
        sources = tuple(dict.fromkeys(profile.elevation_source or ()))
        notes = {"tx_height_evaluated_m": tx_eval_m, "rx_height_agl_m": rx_agl_m, "profile_points": len(profile.distance_m)}
        if rx_agl_m < TERRAIN_MODEL_MIN_HEIGHT_M:
            notes["skipped"] = "receiving antenna less than 1 m above the ground below it"
            return float("nan"), float("nan"), False, sources, notes
        r = terrain_model.terrain_loss(
            profile, f_hz, tx_eval_m, rx_agl_m, tx.polarization,
            location_pct=prop.location_pct, time_pct=prop.time_pct, model=prop.terrain_model,
            **self._refractivity_kwargs,
        )
        corr_db = 0.0
        if tx.height_agl_m < TERRAIN_MODEL_MIN_HEIGHT_M:
            corr_db = near_db - near(TERRAIN_MODEL_MIN_HEIGHT_M)
        notes["terrain_model_notes"] = r.notes
        return float(r.basic_loss_db), float(corr_db), bool(r.in_validity_range), sources, notes


def received_power(scenario: ScenarioSpec, transmitter: TransmitterSpec, platform: GeoPoint, attitude: Attitude) -> LinkResult:
    """Median received power (no shadowing or fading) at the receiver input, dBm.

    Opens the elevation data on every call; for many calls build one Link instead.
    """
    return Link(scenario).received_power(transmitter, platform, attitude)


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

