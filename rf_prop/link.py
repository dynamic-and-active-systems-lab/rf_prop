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
For many transmitter positions against many platform positions, Link.received_power_batch gives
the same numbers in one call (docs/INTERFACES.md section 14), and with workers=k splits the
transmitter positions over k processes that the Link keeps between calls (Link.close ends them).
"""

from __future__ import annotations

import contextlib
import inspect
import io
import logging
import math
import multiprocessing
import weakref
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, fields

import numpy as np
from pyproj import Geod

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

# Profile points built and read at a time by received_power_batch, to bound its memory (about
# 100 bytes per point). Does not change any result.
_BATCH_PROFILE_POINTS = 1 << 20
# The WGS84 geodesic, as terrain.terrain_profile computes it (Karney's algorithms through pyproj).
_GEOD = Geod(ellps="WGS84")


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
    # The transmitter pattern toward the receiving antenna (docs/INTERFACES.md section 15), a positive
    # dB loss. Filled by Link.faded_power; 0.0 from received_power or with the pattern off.
    pattern_db: float = 0.0

    @property
    def faded_power_dbm(self) -> float:
        """The received power with shadowing, fast fading and the transmitter pattern: received_power_dbm
        stays the median."""
        return self.received_power_dbm - self.shadowing_db - self.fading_db - self.pattern_db


@dataclass
class BatchResult:
    """Link.received_power_batch's result: N transmitter positions by M platform positions.

    Every numeric LinkResult field is here as a float64 array of shape (N, M) with the same name
    and meaning (far_in_validity_range as bool). Element (i, j) is what Link.received_power gives
    for transmitter position i and platform position j, to within 1e-6 dB (docs/INTERFACES.md
    section 14). notes and elevation_sources are not returned. Fading is not in the batch, so
    shadowing_db and fading_db are 0, as received_power gives them.

    valid: False where a pair was masked because the terrain data does not cover it
    (outside="mask"); every float field is NaN there. at_floor: True where received_power_dbm
    was below null_floor_dbm (including -inf straight under a dipole) and was replaced by it; the
    components keep their true values.
    """

    received_power_dbm: np.ndarray
    ground_distance_m: np.ndarray
    slant_range_m: np.ndarray
    elevation_at_rx_deg: np.ndarray
    azimuth_rx_to_tx_deg: np.ndarray
    tx_ground_amsl_m: np.ndarray
    rx_height_above_tx_ground_m: np.ndarray
    rx_gain_direct_dbi: np.ndarray
    near_loss_db: np.ndarray
    far_loss_db: np.ndarray
    far_basic_loss_db: np.ndarray
    far_height_correction_db: np.ndarray
    far_in_validity_range: np.ndarray
    blend_weight: np.ndarray
    blended_loss_db: np.ndarray
    polarization_loss_db: np.ndarray
    cable_loss_db: np.ndarray
    tx_cover_loss_db: np.ndarray
    shadowing_db: np.ndarray
    fading_db: np.ndarray
    valid: np.ndarray
    at_floor: np.ndarray


class Link:
    """The link model for one scenario: elevation data, ground, antenna and settings, opened once."""

    def __init__(self, scenario: ScenarioSpec, dem: terrain.Dem | None = None):
        self.scenario = scenario
        site = scenario.site
        self._dem_given = dem  # handed to worker processes, which otherwise open the scenario's own data
        self.dem = dem if dem is not None else terrain.Dem.from_site(site, elevation_order(scenario))
        self._pool: ProcessPoolExecutor | None = None
        self._pool_workers = 0
        self._pool_finalizer = None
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
        """received_power, plus shadowing and fast fading at the platform's reported position and
        the transmitter pattern toward the receiving antenna.

        received_power_dbm stays the median; shadowing_db, fading_db and pattern_db are filled (0.0
        when the scenario's fading, or the pattern for this transmitter, is off) and faded_power_dbm
        combines them (docs/INTERFACES.md sections 13 and 15). The fields and patterns are built from
        the scenario's seed on the first call.

        The pattern's direction is the receiver's line of sight turned around: azimuth
        azimuth_rx_to_tx_deg + 180 (mod 360) and elevation -elevation_at_rx_deg, the platform's
        elevation above the transmitter's horizon. That treats the two points' local verticals as
        parallel; they differ by the ground distance over the earth's radius, 0.0045 degrees at 500 m.
        """
        from .fading import FadingField  # imported here so link.py's other lines stay as they were
        from .transmitter_pattern import TransmitterPattern

        result = self.received_power(transmitter, platform, attitude)
        fields = self.__dict__.get("_fading_field")
        if fields is None:
            fields = self._fading_field = FadingField(self.scenario)
        if fields.enabled:
            tid = transmitter.id
            result.shadowing_db = float(fields.shadowing_db(tid, platform.lat_deg, platform.lon_deg))
            result.fading_db = float(fields.fast_fading_db(tid, platform.lat_deg, platform.lon_deg, platform.amsl_m))
        patterns = self.__dict__.get("_tx_pattern")
        if patterns is None:
            patterns = self._tx_pattern = TransmitterPattern(self.scenario)
        if patterns.enabled:
            az_tx_deg = (result.azimuth_rx_to_tx_deg + 180.0) % 360.0
            el_tx_deg = -result.elevation_at_rx_deg
            result.pattern_db = float(patterns.pattern_db(transmitter.id, az_tx_deg, el_tx_deg))
        return result

    def received_power_batch(
        self,
        transmitter: TransmitterSpec,
        tx_lat_deg,
        tx_lon_deg,
        platform_lat_deg,
        platform_lon_deg,
        platform_amsl_m,
        attitude: Attitude | Sequence[Attitude] | None = None,
        *,
        null_floor_dbm: float | None = None,
        outside: str = "raise",
        workers: int | None = None,
    ) -> BatchResult:
        """received_power for N transmitter positions against M platform positions, in one call.

        transmitter: everything but the position (height, frequency, EIRP, polarization, cover);
        its own position is ignored. tx_lat_deg, tx_lon_deg: 1-D arrays of length N.
        platform_lat_deg, platform_lon_deg, platform_amsl_m: 1-D arrays of length M, the
        platform's reported positions (the antenna is antenna.height_below_platform_m below).
        attitude: None (level, heading north, as the maps assume), one Attitude for every
        platform position, or a sequence of M.
        null_floor_dbm: None (no floor), or a level that replaces any received_power_dbm below
        it, -inf included; at_floor marks where.
        outside: "raise" raises terrain.OutsideTerrainError if any transmitter position or any
        point of a pair's terrain profile is not covered by the elevation data; "mask" returns
        NaN in every float field of those pairs and valid False.
        workers: None or 1 computes in this process. k > 1 splits the transmitter positions into
        chunks over k worker processes, each with its own Link for this scenario. The pool starts on
        the first such call (each worker opens the elevation data, which takes about as long as
        building a Link) and is kept and reused while workers stays the same; Link.close() ends it.
        The numbers are the same as with workers=None, bit for bit, and so are the errors. The
        workers are started with the "spawn" method, so a script that uses them must call this
        under `if __name__ == "__main__":`.

        Returns a BatchResult whose element (i, j) is what received_power returns for
        transmitter position i and platform position j (docs/INTERFACES.md section 14). The
        same models and the same arithmetic, arranged so that each elevation read and each
        terrain profile is made once: the transmitter's ground is read once per position, the
        profile of each pair is built and read once (received_power builds it twice, for the
        near model's slope and the far model), the near model runs over all pairs at once,
        and the far model only where the blend weight is above 0.
        """
        tx = transmitter
        if outside not in ("raise", "mask"):
            raise ValueError(f"outside must be 'raise' or 'mask', got {outside!r}")
        if null_floor_dbm is not None:
            null_floor_dbm = float(null_floor_dbm)
            if math.isnan(null_floor_dbm):
                raise ValueError("null_floor_dbm must be a number or None, got NaN")
        tx_lat = _vector(tx_lat_deg, "tx_lat_deg")
        tx_lon = _vector(tx_lon_deg, "tx_lon_deg")
        p_lat = _vector(platform_lat_deg, "platform_lat_deg")
        p_lon = _vector(platform_lon_deg, "platform_lon_deg")
        p_amsl = _vector(platform_amsl_m, "platform_amsl_m")
        if tx_lat.shape != tx_lon.shape:
            raise ValueError(f"tx_lat_deg and tx_lon_deg must have the same length, got {tx_lat.size} and {tx_lon.size}")
        if not (p_lat.shape == p_lon.shape == p_amsl.shape):
            raise ValueError(
                "platform_lat_deg, platform_lon_deg and platform_amsl_m must have the same length, "
                f"got {p_lat.size}, {p_lon.size} and {p_amsl.size}"
            )
        for name, lat in (("tx_lat_deg", tx_lat), ("platform_lat_deg", p_lat)):
            if np.any(np.abs(lat) > 90.0):
                raise ValueError(f"{name} must be between -90 and 90 degrees")
        n_tx, n_pf = tx_lat.size, p_lat.size
        attitudes, group = _attitude_groups(attitude, n_pf)
        workers = _check_workers(workers)
        if workers > 1 and n_tx > 1:
            return self._batch_in_pool(workers, tx, tx_lat, tx_lon, p_lat, p_lon, p_amsl, attitudes, group,
                                       null_floor_dbm, outside)
        result, _ = self._batch(tx, tx_lat, tx_lon, p_lat, p_lon, p_amsl, attitudes, group, null_floor_dbm, outside)
        return result

    def close(self) -> None:
        """End the worker processes of received_power_batch, if any. The Link stays usable."""
        if self._pool_finalizer is not None:
            self._pool_finalizer()  # shuts the pool down once; later calls do nothing
        self._pool, self._pool_workers, self._pool_finalizer = None, 0, None

    def __enter__(self) -> "Link":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # --- batch internals ------------------------------------------------------------------------

    def _batch(self, tx, tx_lat, tx_lon, p_lat, p_lon, p_amsl, attitudes, group, null_floor_dbm, outside, defer=False):
        """received_power_batch's work on checked inputs. Returns (BatchResult, uncovered).

        uncovered is None, or (points, pairs, (lat, lon) of the first) for profile points not covered
        by the elevation data. With outside="raise" those raise OutsideTerrainError, unless defer is
        True (a worker's chunk), in which case they are returned for the caller to add up and raise.
        """
        n_tx, n_pf = tx_lat.size, p_lat.size

        sc = self.scenario
        prop = sc.propagation
        f_hz = tx.frequency_hz
        ground = self.ground(f_hz)
        shape = (n_tx, n_pf)

        # The transmitter's ground, read once per position.
        tx_ground, tx_which, _ = self.dem._lookup(tx_lat, tx_lon)
        tx_ok = tx_which >= 0
        if not tx_ok.all() and outside == "raise":
            self.dem._raise_uncovered(tx_lat, tx_lon, tx_which)
        tx_ground = np.where(tx_ok, tx_ground, 0.0)  # placeholders where masked; overwritten by NaN at the end
        tx_amsl = tx_ground + tx.height_agl_m
        rx_amsl = p_amsl - self._antenna_drop_m

        # Geometry for every pair, exactly as received_power computes it, vectorized.
        d_m = np.asarray(geometry.ground_distance_m(p_lat[None, :], p_lon[None, :], tx_lat[:, None], tx_lon[:, None]))
        d_m = np.broadcast_to(d_m, shape).copy()
        az_deg = np.empty(shape)
        el_deg = np.empty(shape)
        slant_m = np.empty(shape)
        tx_target = GeoPoint(tx_lat, tx_lon, tx_amsl)  # look_angles broadcasts over array fields
        for j in range(n_pf):
            a, e, r = geometry.look_angles(GeoPoint(float(p_lat[j]), float(p_lon[j]), float(rx_amsl[j])), tx_target)
            az_deg[:, j], el_deg[:, j], slant_m[:, j] = a, e, r
        rel_z_m = rx_amsl[None, :] - tx_ground[:, None]
        w = np.asarray(blend_weight(d_m, prop.blend_start_m, prop.blend_end_m), dtype=float)

        valid = np.broadcast_to(tx_ok[:, None], shape).copy()
        grp = np.broadcast_to(group[None, :], shape)

        # Per-pair outputs, filled below.
        near_db = np.full(shape, np.nan)
        far_basic_db = np.full(shape, np.nan)
        far_corr_db = np.full(shape, np.nan)
        far_valid = np.zeros(shape, dtype=bool)
        g_direct_dbi = self._gain_by_group(attitudes, grp, az_deg, el_deg)

        # Pairs that need a terrain profile: the near model's slope (rule 6) from 1 m out, and the
        # far model wherever its weight is above 0.
        needs_profile = valid & ((d_m >= NEAR_PLANE_MIN_DISTANCE_M) | ((w > 0.0) & (d_m > 0.0)))
        uncovered_points = 0
        first_uncovered = None
        pairs_uncovered = 0
        flat_ids = np.flatnonzero(needs_profile)
        if flat_ids.size:
            ii, jj = np.unravel_index(flat_ids, shape)
            # The profile's geodesic, transmitter to the point under the platform, as terrain_profile takes it.
            prof_az, _, prof_len = _GEOD.inv(tx_lon[ii], tx_lat[ii], p_lon[jj], p_lat[jj])
            prof_az = np.asarray(prof_az, dtype=float)
            prof_len = np.asarray(prof_len, dtype=float)
            if np.any(prof_len <= 0):
                raise ValueError(
                    "tx_lat_deg, tx_lon_deg, platform_lat_deg, platform_lon_deg: a transmitter and the point under "
                    "a platform coincide, so there is no path to profile"
                )
            spacing = np.minimum(PROFILE_SPACING_M, d_m.ravel()[flat_ids] / (TERRAIN_MODEL_MIN_POINTS - 1))
            n_steps = np.maximum(1, np.ceil(prof_len / spacing - 1e-9)).astype(np.int64)
            for lo, hi in _blocks(n_steps + 1, _BATCH_PROFILE_POINTS):
                found = self._profile_block(
                    tx, f_hz, ground, attitudes, flat_ids[lo:hi], ii[lo:hi], jj[lo:hi], prof_az[lo:hi], prof_len[lo:hi],
                    n_steps[lo:hi], tx_lat, tx_lon, p_lat, p_lon, tx_ground, rx_amsl, d_m, w, az_deg, rel_z_m, grp,
                    g_direct_dbi, valid, near_db, far_basic_db, far_corr_db, far_valid,
                    count_only=first_uncovered is not None and outside == "raise", stop_if_uncovered=outside == "raise",
                )
                if found is not None:
                    n_bad, n_pairs, first = found
                    uncovered_points += n_bad
                    pairs_uncovered += n_pairs
                    if first_uncovered is None:
                        first_uncovered = first
        uncovered = None if first_uncovered is None else (uncovered_points, pairs_uncovered, first_uncovered)
        if uncovered is not None and outside == "raise":
            if defer:
                return None, uncovered
            raise self._profiles_uncovered_error(*uncovered)

        # The near model for pairs without a profile (closer than 1 m: level plane).
        rest = valid & ~needs_profile
        if rest.any():
            k = np.flatnonzero(rest)
            near_db.ravel()[k] = self._near_losses(
                tx, f_hz, ground, attitudes, grp.ravel()[k], d_m.ravel()[k], rel_z_m.ravel()[k],
                np.zeros(k.size), az_deg.ravel()[k], (tx.height_agl_m,),
            )[0]

        # The blend, with received_power's fallback to the near model where the far one is missing.
        far_db = far_basic_db + far_corr_db - g_direct_dbi
        w_used = np.where((w > 0.0) & np.isnan(far_db), 0.0, w)
        with np.errstate(invalid="ignore"):
            blended_db = np.where(
                w_used <= 0.0, near_db, np.where(w_used >= 1.0, far_db, (1.0 - w_used) * near_db + w_used * far_db)
            )
        pol_db = tx.polarization_loss_max_db
        cable_db = sc.receiver.cable_loss_db
        cover_db = np.asarray(cover.cover_loss_db(tx.cover, f_hz, tx.height_agl_m, -el_deg), dtype=float)
        cover_db = np.broadcast_to(cover_db, shape)
        p_dbm = tx.eirp_dbm - pol_db - blended_db - cover_db - cable_db

        out = {
            "received_power_dbm": p_dbm,
            "ground_distance_m": d_m,
            "slant_range_m": slant_m,
            "elevation_at_rx_deg": el_deg,
            "azimuth_rx_to_tx_deg": az_deg,
            "tx_ground_amsl_m": np.broadcast_to(tx_ground[:, None], shape),
            "rx_height_above_tx_ground_m": rel_z_m,
            "rx_gain_direct_dbi": g_direct_dbi,
            "near_loss_db": near_db,
            "far_loss_db": far_db,
            "far_basic_loss_db": far_basic_db,
            "far_height_correction_db": far_corr_db,
            "blend_weight": w_used,
            "blended_loss_db": blended_db,
            "polarization_loss_db": np.full(shape, float(pol_db)),
            "cable_loss_db": np.full(shape, float(cable_db)),
            "tx_cover_loss_db": cover_db,
            "shadowing_db": np.zeros(shape),
            "fading_db": np.zeros(shape),
        }
        out = {k: np.array(v, dtype=np.float64) for k, v in out.items()}  # own, writable copies
        for v in out.values():
            v[~valid] = np.nan
        far_valid &= valid
        at_floor = np.zeros(shape, dtype=bool)
        if null_floor_dbm is not None:
            at_floor = valid & (out["received_power_dbm"] < null_floor_dbm)
            out["received_power_dbm"][at_floor] = null_floor_dbm
        return BatchResult(**out, far_in_validity_range=far_valid, valid=valid, at_floor=at_floor), uncovered

    def _profiles_uncovered_error(self, points, pairs, first) -> terrain.OutsideTerrainError:
        return terrain.OutsideTerrainError(
            f"{points} point(s) on the terrain profiles of {pairs} transmitter-platform pair(s) "
            f"are not covered by elevation source(s) {self.dem.source_names} (first: lat {first[0]:.6f}, "
            f"lon {first[1]:.6f}). Each source covers only the site's bounds plus about 1 km, and only "
            "where it has data."
        )

    def _batch_in_pool(self, workers, tx, tx_lat, tx_lon, p_lat, p_lon, p_amsl, attitudes, group, null_floor_dbm,
                       outside):
        """_batch over chunks of the transmitter positions in worker processes, put back together.

        Every element is computed by the same code as in one process, so the numbers are the same.
        Errors are made the same way too: an uncovered transmitter position is found here, before
        any work is sent, and uncovered profile points are counted in every chunk, added up, and
        reported with the first one in transmitter order, as one process does.
        """
        if outside == "raise":
            _, which, _ = self.dem._lookup(tx_lat, tx_lon)
            if (which < 0).any():
                self.dem._raise_uncovered(tx_lat, tx_lon, which)
        pool = self._worker_pool(workers)
        chunks = np.array_split(np.arange(tx_lat.size), min(tx_lat.size, 4 * workers))  # several per worker, to balance
        futures = [
            pool.submit(_worker_batch, tx, tx_lat[c], tx_lon[c], p_lat, p_lon, p_amsl, attitudes, group, null_floor_dbm,
                        outside)
            for c in chunks
        ]
        parts = [f.result() for f in futures]  # in chunk order; a worker's exception is raised here
        found = [u for _, u in parts if u is not None]
        if found and outside == "raise":
            raise self._profiles_uncovered_error(sum(u[0] for u in found), sum(u[1] for u in found), found[0][2])
        return BatchResult(**{f.name: np.concatenate([getattr(r, f.name) for r, _ in parts], axis=0)
                              for f in fields(BatchResult)})

    def _worker_pool(self, workers: int) -> ProcessPoolExecutor:
        """The Link's pool of worker processes, started on first use or when the count changes."""
        if self._pool is not None and self._pool_workers == workers:
            return self._pool
        self.close()
        pool = ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init_worker,
            initargs=(self.scenario, self._dem_given),
        )
        self._pool, self._pool_workers = pool, workers
        # Shut the pool down if the Link is garbage-collected without close(); refers to the pool, not the Link.
        self._pool_finalizer = weakref.finalize(self, pool.shutdown, wait=False, cancel_futures=True)
        return pool

    def _gain_by_group(self, attitudes, grp, az_deg, el_deg):
        """Gain toward the transmitter along the straight line, for every pair (as received_power)."""
        el_rad = np.radians(el_deg)
        az_rad = np.radians(az_deg)
        east = np.sin(az_rad) * np.cos(el_rad)
        north = np.cos(az_rad) * np.cos(el_rad)
        up = np.sin(el_rad)
        return self._gain_grouped(attitudes, grp, east, north, up)

    def _gain_grouped(self, attitudes, grp, east, north, up):
        """rx_gain_dbi with each element's own attitude: grp[k] indexes attitudes."""
        if len(attitudes) == 1:
            return np.asarray(self.rx_gain_dbi(attitudes[0], east, north, up), dtype=float)
        g = np.empty(np.shape(east))
        for k, att in enumerate(attitudes):
            m = grp == k
            if m.any():
                g[m] = self.rx_gain_dbi(att, east[m], north[m], up[m])
        return g

    def _near_losses(self, tx, f_hz, ground, attitudes, grp, d_m, rel_z_m, slope_rad, az_deg, heights):
        """received_power's near model for many pairs at once, at each transmitter height in heights.

        Every argument but heights is a 1-D array over the pairs. Same arithmetic as
        received_power's near() and rx_amplitude(): the plane through the transmitter's ground point,
        tilted by slope_rad along the path (INTERFACES section 6, rule 6).
        """
        cos_a, sin_a = np.cos(slope_rad), np.sin(slope_rad)
        rx_h_plane_m = rel_z_m * cos_a - d_m * sin_a
        rx_x_plane_m = d_m * cos_a + rel_z_m * sin_a
        rx_h_plane_m = np.where(rx_h_plane_m < 0, 0.0, rx_h_plane_m)
        slope_deg = np.degrees(slope_rad)
        az_rad = np.radians(az_deg)
        sin_az, cos_az = np.sin(az_rad), np.cos(az_rad)

        def rx_amplitude(elev_plane_deg):
            e = np.radians(np.asarray(elev_plane_deg, dtype=float) - slope_deg)
            g_dbi = self._gain_grouped(attitudes, grp, sin_az * np.cos(e), cos_az * np.cos(e), np.sin(e))
            return 10.0 ** (np.asarray(g_dbi, dtype=float) / 20.0)

        out = []
        for tx_h_m in heights:
            t_h = tx_h_m * cos_a
            dist = rx_x_plane_m - tx_h_m * sin_a
            if np.any((np.abs(dist) < 1e-9) & (np.abs(rx_h_plane_m - t_h) < 1e-9)):
                raise ValueError("the receiving antenna and the transmitter are at the same point")
            r = tworay.two_ray(t_h, rx_h_plane_m, np.abs(dist), f_hz, ground, tx.polarization, None, rx_amplitude)
            out.append(np.asarray(r.transmission_loss_db, dtype=float))
        return out

    def _profile_block(
        self, tx, f_hz, ground, attitudes, flat_ids, ii, jj, prof_az, prof_len, n_steps, tx_lat, tx_lon, p_lat, p_lon,
        tx_ground, rx_amsl, d_m, w, az_deg, rel_z_m, grp, g_direct_dbi, valid, near_db, far_basic_db, far_corr_db,
        far_valid, count_only, stop_if_uncovered,
    ):
        """Profiles, slope, near model and far model for one block of pairs; fills the (N, M) arrays.

        Each profile is built as terrain.terrain_profile builds it: ceil(length / spacing) equal
        steps along the geodesic from the transmitter, both ends set exactly. Returns None if every
        point is covered, else (uncovered points, pairs with any, (lat, lon) of the first one);
        those pairs are marked not valid and not evaluated. count_only: only build and read the
        profiles, to count uncovered points for the error message; stop_if_uncovered: evaluate
        nothing in a block that has any (the call will raise).
        """
        counts = n_steps + 1
        starts = np.zeros(counts.size, dtype=np.int64)
        np.cumsum(counts[:-1], out=starts[1:])
        ends = starts + n_steps
        total = int(counts.sum())
        pair_of = np.repeat(np.arange(counts.size), counts)
        step = np.arange(total, dtype=np.int64) - starts[pair_of]
        dist = prof_len[pair_of] * step.astype(np.float64) / n_steps[pair_of].astype(np.float64)
        lon, lat, _ = _GEOD.fwd(tx_lon[ii][pair_of], tx_lat[ii][pair_of], prof_az[pair_of], dist)
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        lat[starts], lon[starts] = tx_lat[ii], tx_lon[ii]
        lat[ends], lon[ends] = p_lat[jj], p_lon[jj]
        dist[ends] = prof_len
        h, which, _ = self.dem._lookup(lat, lon)

        bad = which < 0
        found = None
        if bad.any():
            pair_bad = np.add.reduceat(bad.astype(np.int64), starts) > 0
            first = int(np.flatnonzero(bad)[0])
            found = (int(bad.sum()), int(pair_bad.sum()), (float(lat[first]), float(lon[first])))
            valid.ravel()[flat_ids[pair_bad]] = False
        else:
            pair_bad = np.zeros(counts.size, dtype=bool)
        if count_only or (found is not None and (stop_if_uncovered or pair_bad.all())):
            return found

        ok = ~pair_bad
        ids = flat_ids[ok]
        tg = tx_ground[ii]
        # Least-squares slope of the profile through the transmitter's ground point (rule 6).
        dz = h - tg[pair_of]
        with np.errstate(invalid="ignore"):
            num = np.add.reduceat(dist * dz, starts)
            den = np.add.reduceat(dist * dist, starts)
        d_pairs = d_m.ravel()[flat_ids]
        sl = np.where(d_pairs >= NEAR_PLANE_MIN_DISTANCE_M, np.arctan(num / den), 0.0)

        w_pairs = w.ravel()[flat_ids]
        is_far = ok & (w_pairs > 0.0) & (d_pairs > 0.0)
        low_tx = tx.height_agl_m < TERRAIN_MODEL_MIN_HEIGHT_M
        args = (attitudes, grp.ravel()[ids], d_pairs[ok], rel_z_m.ravel()[ids], sl[ok], az_deg.ravel()[ids])
        heights = (tx.height_agl_m, TERRAIN_MODEL_MIN_HEIGHT_M) if (low_tx and is_far.any()) else (tx.height_agl_m,)
        near = self._near_losses(tx, f_hz, ground, *args, heights)
        near_db.ravel()[ids] = near[0]
        if not is_far.any():
            return found

        # The far model, pair by pair: ITU-R P.1812 through Py1812 (INTERFACES section 6).
        near_ok = np.full(counts.size, np.nan)
        near_ok[ok] = near[0]
        near_1m = np.full(counts.size, np.nan)
        if low_tx:
            near_1m[ok] = near[1]
        site = self.scenario.site
        prop = self.scenario.propagation
        clutter = site.clutter if prop.path_clutter else None
        on_surface = np.array([name in self._surface_sources for name in self.dem.source_names] + [False])
        tx_eval_m = max(tx.height_agl_m, TERRAIN_MODEL_MIN_HEIGHT_M)
        for k in np.flatnonzero(is_far):
            s, e = int(starts[k]), int(ends[k]) + 1
            fid = flat_ids[k]
            rx_agl_m = float(rx_amsl[jj[k]]) - float(h[e - 1])
            if rx_agl_m < TERRAIN_MODEL_MIN_HEIGHT_M:
                continue  # received_power's "skipped": far stays NaN and the near model is used alone
            n = e - s
            if clutter is None:
                clutter_class = clutter_height = None
            else:
                clutter_class = [clutter.clutter_class] * n
                # INTERFACES section 6, rule 3, as _zero_clutter_on_surface_points applies it.
                clutter_height = np.where(on_surface[which[s:e]], 0.0, np.full(n, float(clutter.height_m)))
            profile = TerrainProfile(
                distance_m=dist[s:e], ground_amsl_m=h[s:e], lat_deg=lat[s:e], lon_deg=lon[s:e],
                clutter_class=clutter_class, clutter_height_m=clutter_height,
            )
            basic_db, in_range = self._p1812(profile, f_hz, tx_eval_m, rx_agl_m, tx.polarization)
            far_basic_db.ravel()[fid] = basic_db
            far_valid.ravel()[fid] = in_range
            far_corr_db.ravel()[fid] = (near_ok[k] - near_1m[k]) if low_tx else 0.0
        return found

    def _p1812(self, profile, f_hz, tx_h_m, rx_h_m, polarization):
        """terrain_model.terrain_loss's basic loss and validity flag, without its diagnostic notes.

        The same inputs (terrain_model.p1812_inputs) and the same call to Py1812's bt_loss as
        terrain_model.run_p1812, with its debug log off: the log only records intermediate values
        and does not change the result. Any other terrain model goes through terrain_loss itself.
        """
        prop = self.scenario.propagation
        if prop.terrain_model != "p1812":
            r = terrain_model.terrain_loss(
                profile, f_hz, tx_h_m, rx_h_m, polarization, location_pct=prop.location_pct,
                time_pct=prop.time_pct, model=prop.terrain_model, **self._refractivity_kwargs,
            )
            return float(r.basic_loss_db), bool(r.in_validity_range)
        inputs, problems = terrain_model.p1812_inputs(
            profile, f_hz, tx_h_m, rx_h_m, polarization, location_pct=prop.location_pct, time_pct=prop.time_pct,
            **self._refractivity_kwargs,
        )
        p1812 = terrain_model._p1812_module()
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):  # Py1812 prints its range warnings
            lb_db, _ = p1812.bt_loss(
                inputs.f, inputs.p, np.array(inputs.d, dtype=float), np.array(inputs.h, dtype=float),
                np.array(inputs.R, dtype=float), np.array(inputs.zone, dtype=int), inputs.htg, inputs.hrg,
                inputs.pol, inputs.phi_t, inputs.phi_r, inputs.lam_t, inputs.lam_r, pL=inputs.pL,
                sigmaL=inputs.sigmaL, DN=inputs.DN, N0=inputs.N0, dct=inputs.dct, dcr=inputs.dcr,
                flag4=inputs.flag4, debug=0,
            )
        for line in printed.getvalue().splitlines():
            if line.strip():
                logger.warning("Py1812: %s", line)
        return float(lb_db), not problems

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


# --- worker processes (received_power_batch with workers > 1) ----------------------------------

_WORKER_LINK: Link | None = None  # the Link of this worker process, built once by _init_worker


def _init_worker(scenario: ScenarioSpec, dem) -> None:
    global _WORKER_LINK
    _WORKER_LINK = Link(scenario, dem)


def _worker_batch(*args):
    """One chunk of received_power_batch in a worker process: (BatchResult or None, uncovered)."""
    return _WORKER_LINK._batch(*args, defer=True)


def _check_workers(workers) -> int:
    """workers as an int >= 1 (None means 1), or ValueError."""
    if workers is None:
        return 1
    if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError(f"workers must be None or a whole number >= 1, got {workers!r}")
    return int(workers)


def _vector(values, name: str) -> np.ndarray:
    """A 1-D float64 array of finite values, or ValueError naming the argument."""
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array, got {a.ndim} dimensions")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


def _attitude_groups(attitude, n: int) -> tuple[list[Attitude], np.ndarray]:
    """The distinct attitudes, and for each of the n platform positions the index of its own.

    None is level and heading north (roll, pitch and yaw 0), as the maps assume.
    """
    if attitude is None:
        attitude = Attitude(0.0, 0.0, 0.0)
    if isinstance(attitude, Attitude):
        return [attitude], np.zeros(n, dtype=np.intp)
    items = list(attitude)
    if len(items) != n:
        raise ValueError(f"attitude: give None, one Attitude, or one per platform position ({n}); got {len(items)}")
    distinct: dict[Attitude, int] = {}
    group = np.empty(n, dtype=np.intp)
    for j, a in enumerate(items):
        if not isinstance(a, Attitude):
            raise ValueError(f"attitude[{j}] must be an Attitude, got {type(a).__name__}")
        group[j] = distinct.setdefault(a, len(distinct))
    return list(distinct), group


def _blocks(counts: np.ndarray, max_total: int):
    """(start, stop) index ranges over counts, each summing to at most max_total (or one item)."""
    lo, n = 0, counts.size
    cum = np.cumsum(counts)
    while lo < n:
        base = cum[lo - 1] if lo else 0
        hi = int(np.searchsorted(cum, base + max_total, side="right"))
        hi = max(hi, lo + 1)
        yield lo, hi
        lo = hi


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

