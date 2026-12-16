"""Fast fading and shadowing: two random losses that depend only on the platform's position.

Owned by task rp1-1. The design is docs/INTERFACES.md section 13; this module implements it and
decides nothing of its own. In short:

- Fast fading is Rician. The complex gain is h(x) = sqrt(K/(K+1)) + sqrt(1/(K+1)) s(x), with
  K = 10^(k_factor_db/10) and the scattered part s(x) = (1/sqrt(N)) sum_n exp(j (k_n . x + phi_n)),
  a sum of N plane waves (R. H. Clarke, "A statistical theory of mobile-radio reception," Bell
  System Technical Journal 47(6), 1968; W. C. Jakes (ed.), Microwave Mobile Communications, Wiley,
  1974, chapter 1). Every wave vector has length 2 pi / wavelength and a direction uniform on the
  sphere; x is the position in meters east, north and up from the site's reference point. For
  large N, s is a unit-power complex Gaussian field, G = |h|^2 is Rician (S. O. Rice, "Statistical
  properties of a sine wave plus random noise," Bell System Technical Journal 27(1), 1948), and
  the field at two positions d apart is correlated as sin(kd)/(kd), k = 2 pi / wavelength.
- The fast-fading loss is -10 log10(G) + 10 log10(G_median), so its median over positions is
  0 dB. k_factor_db = +inf (`.inf` in YAML) means no scattered part: G = 1 everywhere and the
  loss is exactly 0 dB, so shadowing can be used alone (docs/INTERFACES.md section 14). Writing s = (X + jY)/sqrt(2) with X and Y standard normal,
  2 (K+1) G = (X + sqrt(2K))^2 + Y^2, which is noncentral chi-square with 2 degrees of freedom
  and noncentrality 2K. So G_median = ncx2.median(2, 2K) / (2 (K+1)). For K = 0 (k_factor_db
  = -inf, Rayleigh) G is exponential with mean 1 and G_median = ln 2.
- Shadowing is a Gaussian random field in dB, sigma sqrt(2/N) sum_n cos(k_n . x + phi_n), x east
  and north only, each k_n horizontal with a uniform direction and a length drawn from the
  spectrum of the exponential correlation exp(-d / d_c) (M. Gudmundson, "Correlation model for
  shadow fading in mobile radio systems," Electronics Letters 27(23), 1991):
  |k_n| = sqrt((1 - u)^(-2) - 1) / d_c, u uniform on [0, 1). That is the inverse of the
  cumulative distribution of |k| under the two-dimensional spectrum, proportional to
  (1 + k^2 d_c^2)^(-3/2): its CDF is 1 - (1 + k^2 d_c^2)^(-1/2).

Random draws (contract sections 8 and 13). Every number comes from rng.stream(seed,
"fast_fading") or rng.stream(seed, "shadowing"), each created once per FadingField, and is taken
with Generator.random (uniform on [0, 1)). Transmitters are taken in the scenario's order, and
each takes a fixed count, so adding a transmitter at the end changes no other transmitter's field:

- fast_fading, per transmitter: an (N, 2) block for the N directions (row n gives
  up = 2 u - 1 and azimuth = 2 pi v, so the direction is uniform on the sphere), then N phases
  (2 pi w). N = fast_fading_waves.
- shadowing, per transmitter: N lengths (u above), then N azimuths (2 pi v), then N phases
  (2 pi w). N = shadowing_waves.

Draws are taken even when shadowing_sigma_db is 0, so the count never depends on the values.

Shadowing covariance (docs/INTERFACES.md section 14). The ensemble covariance of the shadowing at
P positions, the average over seeds that the construction above targets, is
sigma^2 exp(-d_ij / d_c), with d_ij the horizontal geodesic distance between positions i and j
(Gudmundson 1991, as above): shadowing_correlation, shadowing_covariance_db2 and
FadingField.shadowing_covariance_db2. It is exact for the construction: the average over seeds of
(2/N) sum_n cos(k_n . x + phi_n) cos(k_n . y + phi_n) is the average of cos(k . (x - y)), which
for a uniform direction is the average of J0(|k| d), and the length distribution was chosen so
that this is exp(-d / d_c). The field itself measures d in the site's east-north plane, the
covariance along the geodesic; over a site the two differ by far less than a millimeter per
kilometer. The exponential is a positive definite function in the plane (its two-dimensional
Fourier transform, the spectrum above, is positive), so the matrix is positive semidefinite.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from . import geometry, rng
from .scenario import ScenarioError, ScenarioSpec
from .types import FloatArray, GeoPoint

logger = logging.getLogger(__name__)

SPEED_OF_LIGHT_M_PER_S = 299_792_458.0  # exact, by the SI definition of the meter

FAST_FADING_STREAM = "fast_fading"
SHADOWING_STREAM = "shadowing"
DEFAULT_FAST_FADING_WAVES = 64
DEFAULT_SHADOWING_WAVES = 200

REQUIRED_KEYS = ("k_factor_db", "shadowing_sigma_db", "shadowing_corr_distance_m")
OPTIONAL_KEYS = ("enabled", "fast_fading_waves", "shadowing_waves")

# Positions per block when summing the waves, so a large map does not build one huge
# positions-by-waves array at once. Does not change any result.
_CHUNK = 1 << 15


@dataclass(frozen=True)
class FadingSettings:
    """The scenario's `fading` section, checked (docs/INTERFACES.md section 13)."""

    enabled: bool
    k_factor_db: float = -math.inf
    shadowing_sigma_db: float = 0.0
    shadowing_corr_distance_m: float = 1.0
    fast_fading_waves: int = DEFAULT_FAST_FADING_WAVES
    shadowing_waves: int = DEFAULT_SHADOWING_WAVES

    @property
    def k_linear(self) -> float:
        """K as a power ratio; 0 for k_factor_db = -inf (Rayleigh), inf for +inf (no scattered part)."""
        return 0.0 if self.k_factor_db == -math.inf else 10.0 ** (self.k_factor_db / 10.0)


@dataclass(frozen=True)
class _Waves:
    """One transmitter's frozen plane waves: wave vectors (rad/m, one row per wave) and phases (rad)."""

    k_rad_per_m: FloatArray
    phase_rad: FloatArray


def read_settings(fading: dict, where: str = "fading") -> FadingSettings:
    """Check a scenario's `fading` section.

    No section, or `enabled` false or absent: fading is off, and the other values are not read
    (so a placeholder section does not stop a scenario loading). Unknown keys are rejected either
    way. With `enabled: true` the three physical values are required.
    """
    if fading is None:
        fading = {}
    if not isinstance(fading, dict):
        raise ScenarioError(f"{where}: expected a mapping, got {type(fading).__name__}")
    allowed = REQUIRED_KEYS + OPTIONAL_KEYS
    unknown = set(fading) - set(allowed)
    if unknown:
        raise ScenarioError(f"{where}: unknown key(s) {sorted(unknown)}; allowed: {sorted(allowed)}")
    enabled = fading.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ScenarioError(f"{where}.enabled: must be true or false, got {enabled!r}")
    if not enabled:
        return FadingSettings(enabled=False)
    missing = [k for k in REQUIRED_KEYS if k not in fading]
    if missing:
        raise ScenarioError(f"{where}: with enabled true, missing key(s) {missing}; they have no defaults")

    k_db = _number(fading, "k_factor_db", where)
    if math.isnan(k_db):
        raise ScenarioError(f"{where}.k_factor_db: must be a number, -.inf (Rayleigh) or .inf (no fast fading), got {k_db!r}")
    sigma_db = _number(fading, "shadowing_sigma_db", where)
    if not (math.isfinite(sigma_db) and sigma_db >= 0.0):
        raise ScenarioError(f"{where}.shadowing_sigma_db: must be finite and >= 0, got {sigma_db!r}")
    corr_m = _number(fading, "shadowing_corr_distance_m", where)
    if not (math.isfinite(corr_m) and corr_m > 0.0):
        raise ScenarioError(f"{where}.shadowing_corr_distance_m: must be finite and > 0, got {corr_m!r}")
    return FadingSettings(
        enabled=True,
        k_factor_db=k_db,
        shadowing_sigma_db=sigma_db,
        shadowing_corr_distance_m=corr_m,
        fast_fading_waves=_count(fading, "fast_fading_waves", DEFAULT_FAST_FADING_WAVES, where),
        shadowing_waves=_count(fading, "shadowing_waves", DEFAULT_SHADOWING_WAVES, where),
    )


def rician_median_gain(k_linear: float) -> float:
    """Median of the Rician power gain G (mean 1) for a K-factor given as a power ratio.

    2 (K+1) G is noncentral chi-square, 2 degrees of freedom, noncentrality 2K (module
    docstring). K = 0 is the exponential distribution, median ln 2. K = inf is no scattered part:
    G = 1 always, so the median is 1.
    """
    if not (k_linear >= 0.0):
        raise ValueError(f"k_linear must be >= 0, got {k_linear!r}")
    if k_linear == math.inf:
        return 1.0
    if k_linear == 0.0:
        return math.log(2.0)
    from scipy.stats import ncx2

    return float(ncx2.median(2, 2.0 * k_linear)) / (2.0 * (k_linear + 1.0))


class FadingField:
    """Fast fading and shadowing for every transmitter of a scenario, frozen at construction.

    After construction both losses are plain functions of position: the same position always
    gives the same value. Both are positive dB losses (weaker signal), with median 0 dB over
    positions, to be added to the link loss after the blend (docs/INTERFACES.md sections 3 and 13).
    """

    def __init__(self, scenario: ScenarioSpec):
        self.settings = read_settings(scenario.fading, f"{scenario.path}: fading")
        self._origin = scenario.site.reference
        self._ids = tuple(t.id for t in scenario.transmitters)
        if len(set(self._ids)) != len(self._ids):
            raise ValueError(f"scenario transmitter ids must be unique, got {list(self._ids)}")
        self._fast: dict[str, _Waves] = {}
        self._shadow: dict[str, _Waves] = {}
        self._g_median = 1.0
        if not self.settings.enabled:
            return
        s = self.settings
        self._g_median = rician_median_gain(s.k_linear)
        k = s.k_linear
        if k == math.inf:  # no scattered part (section 14): h = 1 exactly
            self._direct, self._scatter = 1.0, 0.0
        else:
            self._direct = math.sqrt(k / (k + 1.0))
            self._scatter = math.sqrt(1.0 / (k + 1.0))
        fast_gen = rng.stream(scenario.seed, FAST_FADING_STREAM)
        shadow_gen = rng.stream(scenario.seed, SHADOWING_STREAM)
        for tx in scenario.transmitters:
            wavelength_m = SPEED_OF_LIGHT_M_PER_S / tx.frequency_hz
            self._fast[tx.id] = _fast_waves(fast_gen, s.fast_fading_waves, wavelength_m)
            self._shadow[tx.id] = _shadow_waves(shadow_gen, s.shadowing_waves, s.shadowing_corr_distance_m)

    @property
    def enabled(self) -> bool:
        return self.settings.enabled

    @property
    def median_gain(self) -> float:
        """G_median, the median of the Rician power gain for this field's K (1.0 when not enabled)."""
        return self._g_median

    def shadowing_db(self, transmitter_id: str, lat_deg: ArrayLike, lon_deg: ArrayLike) -> FloatArray:
        """Shadowing loss, dB (positive is weaker), at the platform's horizontal position(s).

        The same at every height over a spot (docs/INTERFACES.md section 13). Arguments broadcast;
        returns float64 of the broadcast shape (0-dimensional for scalars).
        """
        self._check_id(transmitter_id)
        if not self.enabled:
            return np.zeros(np.broadcast_shapes(np.shape(lat_deg), np.shape(lon_deg)), dtype=np.float64)
        # East and north only; the up coordinate is not used, so the height given here does not matter.
        east, north, _ = geometry.geodetic_to_enu(lat_deg, lon_deg, 0.0, self._origin_point())
        w = self._shadow[transmitter_id]
        n = w.phase_rad.size
        amp = self.settings.shadowing_sigma_db * math.sqrt(2.0 / n)
        xy = np.stack([east, north], axis=-1)
        return _wave_sum(xy, w, lambda phase: amp * np.cos(phase).sum(axis=-1))

    def fast_fading_db(
        self, transmitter_id: str, lat_deg: ArrayLike, lon_deg: ArrayLike, amsl_m: ArrayLike
    ) -> FloatArray:
        """Rician fast-fading loss, dB (positive is weaker), at the platform's position(s).

        -10 log10(G) + 10 log10(G_median), so the median over positions is 0 dB. Arguments
        broadcast; returns float64 of the broadcast shape (0-dimensional for scalars).
        """
        self._check_id(transmitter_id)
        if not self.enabled or self._scatter == 0.0:
            # Off, or k_factor_db = +inf: no scattered part, so the loss is exactly 0 dB.
            shape = np.broadcast_shapes(np.shape(lat_deg), np.shape(lon_deg), np.shape(amsl_m))
            return np.zeros(shape, dtype=np.float64)
        s = self._scattered(transmitter_id, lat_deg, lon_deg, amsl_m)
        h = self._direct + self._scatter * s
        g = h.real**2 + h.imag**2
        with np.errstate(divide="ignore"):
            # G = 0 exactly (never seen in practice) gives an infinite loss, which is the physics.
            return np.asarray(-10.0 * np.log10(g) + 10.0 * math.log10(self._g_median), dtype=np.float64)

    def shadowing_covariance_db2(self, lat_deg: ArrayLike, lon_deg: ArrayLike) -> FloatArray:
        """Ensemble covariance of the shadowing at P platform positions, dB squared, shape (P, P).

        shadowing_covariance_db2 with this field's shadowing_sigma_db and
        shadowing_corr_distance_m; all zeros when fading is not enabled (the shadowing is then 0
        everywhere). The same for every transmitter; different transmitters' shadowing is
        independent, so their cross-covariance is 0 (docs/INTERFACES.md section 14).
        """
        lat, lon = _positions(lat_deg, lon_deg)
        if not self.enabled:
            return np.zeros((lat.size, lat.size), dtype=np.float64)
        s = self.settings
        return shadowing_covariance_db2(s.shadowing_sigma_db, s.shadowing_corr_distance_m, lat, lon)

    # --- internals ---------------------------------------------------------------------------

    def _scattered(self, transmitter_id: str, lat_deg, lon_deg, amsl_m) -> np.ndarray:
        """The scattered part s(x), complex, unit power over positions (fading must be enabled)."""
        east, north, up = geometry.geodetic_to_enu(lat_deg, lon_deg, amsl_m, self._origin_point())
        w = self._fast[transmitter_id]
        scale = 1.0 / math.sqrt(w.phase_rad.size)
        xyz = np.stack([east, north, up], axis=-1)
        return _wave_sum(xyz, w, lambda phase: scale * np.exp(1j * phase).sum(axis=-1), dtype=np.complex128)

    def _origin_point(self) -> GeoPoint:
        o = self._origin
        return GeoPoint(o.lat_deg, o.lon_deg, 0.0 if o.amsl_m is None else o.amsl_m)

    def _check_id(self, transmitter_id: str) -> None:
        if transmitter_id not in self._ids:
            raise ValueError(f"transmitter_id {transmitter_id!r} is not in the scenario; it has {list(self._ids)}")


def shadowing_correlation(corr_distance_m: float, lat_deg: ArrayLike, lon_deg: ArrayLike) -> FloatArray:
    """Correlation of the shadowing between P positions: exp(-d_ij / corr_distance_m), shape (P, P).

    lat_deg, lon_deg: 1-D arrays of length P. d_ij is the horizontal geodesic distance in meters
    (docs/INTERFACES.md section 2); shadowing ignores height, so positions over one spot have
    correlation 1 (Gudmundson 1991; docs/INTERFACES.md sections 13 and 14). The matrix is
    symmetric, with ones on the diagonal, and positive semidefinite.
    """
    corr_distance_m = float(corr_distance_m)
    if not (math.isfinite(corr_distance_m) and corr_distance_m > 0.0):
        raise ValueError(f"corr_distance_m must be finite and > 0, got {corr_distance_m!r}")
    lat, lon = _positions(lat_deg, lon_deg)
    # Upper triangle only, mirrored, so the matrix is exactly symmetric whatever the geodesic's rounding.
    iu, ju = np.triu_indices(lat.size, k=1)
    d_m = geometry.ground_distance_m(lat[iu], lon[iu], lat[ju], lon[ju])
    out = np.eye(lat.size, dtype=np.float64)
    out[iu, ju] = np.exp(-d_m / corr_distance_m)
    out[ju, iu] = out[iu, ju]
    return out


def shadowing_covariance_db2(sigma_db: float, corr_distance_m: float, lat_deg: ArrayLike, lon_deg: ArrayLike) -> FloatArray:
    """Covariance of the shadowing between P positions, dB squared, shape (P, P).

    sigma_db**2 times shadowing_correlation: the ensemble covariance of the field of
    docs/INTERFACES.md section 13 for one transmitter (section 14). Not the sample covariance of
    one seed's field, which scatters around it.
    """
    sigma_db = float(sigma_db)
    if not (math.isfinite(sigma_db) and sigma_db >= 0.0):
        raise ValueError(f"sigma_db must be finite and >= 0, got {sigma_db!r}")
    return sigma_db * sigma_db * shadowing_correlation(corr_distance_m, lat_deg, lon_deg)


# --- helpers ------------------------------------------------------------------------------------


def _positions(lat_deg: ArrayLike, lon_deg: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """1-D float64 latitude and longitude arrays of one length, or ValueError naming the argument."""
    lat = np.asarray(lat_deg, dtype=np.float64)
    lon = np.asarray(lon_deg, dtype=np.float64)
    for name, a in (("lat_deg", lat), ("lon_deg", lon)):
        if a.ndim != 1:
            raise ValueError(f"{name} must be a 1-D array, got {a.ndim} dimensions")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{name} must be finite")
    if lat.size != lon.size:
        raise ValueError(f"lat_deg and lon_deg must have the same length, got {lat.size} and {lon.size}")
    if np.any(np.abs(lat) > 90.0):
        raise ValueError("lat_deg must be between -90 and 90 degrees")
    return lat, lon


def _number(d: dict, key: str, where: str) -> float:
    v = d[key]
    # PyYAML reads some exponent notation as a string; accept a string that parses as a number,
    # as scenario.py does.
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            pass
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ScenarioError(f"{where}.{key}: expected a number, got {v!r}")
    return float(v)


def _count(d: dict, key: str, default: int, where: str) -> int:
    if key not in d:
        return default
    v = d[key]
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise ScenarioError(f"{where}.{key}: must be a positive integer, got {v!r}")
    return int(v)


def _fast_waves(gen: np.random.Generator, n: int, wavelength_m: float) -> _Waves:
    """N wave vectors of length 2 pi / wavelength, directions uniform on the sphere, and N phases."""
    uv = gen.random((n, 2))
    phase = 2.0 * math.pi * gen.random(n)
    up = 2.0 * uv[:, 0] - 1.0  # cosine of the angle from vertical: uniform on [-1, 1] for a uniform sphere
    az = 2.0 * math.pi * uv[:, 1]
    horiz = np.sqrt(np.clip(1.0 - up * up, 0.0, None))
    k = 2.0 * math.pi / wavelength_m
    kvec = k * np.stack([horiz * np.sin(az), horiz * np.cos(az), up], axis=-1)
    return _Waves(kvec, phase)


def _shadow_waves(gen: np.random.Generator, n: int, corr_distance_m: float) -> _Waves:
    """N horizontal wave vectors with lengths from the exponential correlation's spectrum, and N phases."""
    u = gen.random(n)
    az = 2.0 * math.pi * gen.random(n)
    phase = 2.0 * math.pi * gen.random(n)
    k = np.sqrt((1.0 - u) ** -2 - 1.0) / corr_distance_m
    kvec = np.stack([k * np.sin(az), k * np.cos(az)], axis=-1)
    return _Waves(kvec, phase)


def _wave_sum(x: np.ndarray, w: _Waves, reduce, dtype=np.float64) -> np.ndarray:
    """Apply reduce to the phases k_n . x + phi_n, block by block over positions; x is (..., dims)."""
    shape = x.shape[:-1]
    flat = x.reshape(-1, x.shape[-1])
    out = np.empty(flat.shape[0], dtype=dtype)
    for i in range(0, flat.shape[0], _CHUNK):
        phase = flat[i:i + _CHUNK] @ w.k_rad_per_m.T + w.phase_rad
        out[i:i + _CHUNK] = reduce(phase)
    return out.reshape(shape)
