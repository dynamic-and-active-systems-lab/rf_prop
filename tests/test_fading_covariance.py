"""Tests for the shadowing covariance and k_factor_db: .inf (task rp1-2; docs/INTERFACES.md section 14).

- test_correlation_is_the_exponential_formula and test_covariance_is_sigma_squared_times_correlation:
  the functions against exp(-d_ij / d_c), with d_ij from geometry.ground_distance_m.
- test_matrix_is_symmetric_and_positive_semidefinite: exactly symmetric, and the smallest
  eigenvalue not below -1e-9 times the largest, on random and on clustered positions.
- test_matches_sample_covariance_over_seeds: the function against the sample covariance of
  FadingField.shadowing_db over many seeds. Tolerance: 4 standard errors, the standard error of
  each element being the spread of the per-seed products S_i S_j divided by the square root of the
  number of seeds (a two-sided chance of about 6 in 100,000 that a correct model fails), as in
  tests/test_fading.py. The seeds are fixed, so the outcome is the same on every run.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from rf_prop import fading, geometry
from rf_prop.scenario import (
    AntennaSpec,
    Bounds,
    PropagationSpec,
    ReceiverSpec,
    ScenarioError,
    ScenarioSpec,
    SiteSpec,
    TransmitterSpec,
)
from rf_prop.types import GeoPoint

LAT0, LON0 = 54.43, -2.96
ORIGIN = GeoPoint(LAT0, LON0, 0.0)
F_HZ = 173.3e6
Z = 4.0  # standard errors allowed


def scenario(fad, seed=1, ids=("a",)) -> ScenarioSpec:
    site = SiteSpec(name="flat", folder=Path("."), reference=GeoPoint(LAT0, LON0),
                    bounds=Bounds(LAT0 - 0.1, LAT0 + 0.1, LON0 - 0.1, LON0 + 0.1), elevation_sources=(),
                    default_elevation=(), ground_type="medium_dry_ground", ground=None, clutter=None)
    txs = tuple(TransmitterSpec(id=i, position=GeoPoint(LAT0, LON0), height_agl_m=0.05, frequency_hz=F_HZ,
                                eirp_dbm=-20.0) for i in ids)
    rx = ReceiverSpec("generic", -160.0, 1.0, AntennaSpec("isotropic", "hanging", 0.0))
    return ScenarioSpec(name="t", path=Path("t.yaml"), seed=seed, site=site, transmitters=txs, receiver=rx,
                        propagation=PropagationSpec(), fading=fad)


def settings(k_factor_db=6.0, sigma_db=5.0, corr_m=20.0):
    return dict(enabled=True, k_factor_db=k_factor_db, shadowing_sigma_db=sigma_db, shadowing_corr_distance_m=corr_m)


def points(east_m, north_m):
    lat, lon, _ = geometry.enu_to_geodetic(np.asarray(east_m, float), np.asarray(north_m, float),
                                           np.zeros(len(east_m)), ORIGIN)
    return lat, lon


def test_correlation_is_the_exponential_formula():
    r = np.random.default_rng(3)
    lat, lon = points(r.uniform(-300, 300, 25), r.uniform(-300, 300, 25))
    c = fading.shadowing_correlation(20.0, lat, lon)
    d = geometry.ground_distance_m(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    # 1e-9: the function computes each pair's distance once, from i to j, and mirrors it; the geodesic
    # from j to i can differ by about 1e-10 m (Karney's algorithm is accurate to about 15 nm).
    np.testing.assert_allclose(c, np.exp(-d / 20.0), rtol=0, atol=1e-9)
    np.testing.assert_array_equal(np.diag(c), 1.0)
    # Known distances: 20 m east is exp(-1), 40 m north exp(-2) (geodesic vs ENU: well under 1 mm here).
    lat, lon = points([0.0, 20.0, 0.0], [0.0, 0.0, 40.0])
    c = fading.shadowing_correlation(20.0, lat, lon)
    assert c[0, 1] == pytest.approx(math.exp(-1.0), abs=1e-6)
    assert c[0, 2] == pytest.approx(math.exp(-2.0), abs=1e-6)


def test_positions_over_one_spot_have_correlation_one():
    # Shadowing ignores height: the functions take only latitude and longitude, so two positions at
    # different heights over one spot are the same point to them.
    lat, lon = points([10.0, 10.0, 50.0], [5.0, 5.0, 0.0])
    c = fading.shadowing_correlation(20.0, lat, lon)
    assert c[0, 1] == 1.0
    f = fading.FadingField(scenario(settings()))
    s = f.shadowing_db("a", lat, lon)
    assert s[0] == s[1]  # and the field agrees


def test_covariance_is_sigma_squared_times_correlation():
    lat, lon = points([0.0, 15.0, -30.0, 70.0], [0.0, 25.0, 10.0, -5.0])
    corr = fading.shadowing_correlation(35.0, lat, lon)
    np.testing.assert_array_equal(fading.shadowing_covariance_db2(4.0, 35.0, lat, lon), 16.0 * corr)
    f = fading.FadingField(scenario(settings(sigma_db=4.0, corr_m=35.0)))
    np.testing.assert_array_equal(f.shadowing_covariance_db2(lat, lon), 16.0 * corr)
    np.testing.assert_array_equal(fading.shadowing_covariance_db2(0.0, 35.0, lat, lon), np.zeros((4, 4)))


def test_disabled_field_has_zero_covariance():
    f = fading.FadingField(scenario({}))
    lat, lon = points([0.0, 15.0], [0.0, 25.0])
    np.testing.assert_array_equal(f.shadowing_covariance_db2(lat, lon), np.zeros((2, 2)))


@pytest.mark.parametrize("layout", ["random over 2 km", "clustered within 3 m", "a line every 0.5 m"])
def test_matrix_is_symmetric_and_positive_semidefinite(layout):
    r = np.random.default_rng(11)
    if layout == "random over 2 km":
        e, n = r.uniform(-1000, 1000, 300), r.uniform(-1000, 1000, 300)
    elif layout == "clustered within 3 m":  # nearly coincident points: the hardest case numerically
        e, n = r.uniform(-1.5, 1.5, 200), r.uniform(-1.5, 1.5, 200)
    else:
        e, n = np.arange(200) * 0.5, np.zeros(200)
    lat, lon = points(e, n)
    for corr_m in (5.0, 20.0, 200.0):
        c = fading.shadowing_covariance_db2(6.0, corr_m, lat, lon)
        np.testing.assert_array_equal(c, c.T)
        ev = np.linalg.eigvalsh(c)
        assert ev[0] >= -1e-9 * ev[-1], (layout, corr_m, ev[0], ev[-1])


def test_matches_sample_covariance_over_seeds():
    """Sample covariance of the shadowing over 4000 seeds at 6 positions, 0 to 80 m apart, two transmitters.

    The field's mean is 0 by construction, so the estimate of element (i, j) is the average over
    seeds of S_i S_j. Different transmitters are independent, so their cross-covariance must be 0.
    """
    sigma_db, corr_m, n_seeds = 5.0, 20.0, 4000
    lat, lon = points([0.0, 5.0, 0.0, -14.1, 40.0, 0.0], [0.0, 0.0, 10.0, -14.1, 0.0, -80.0])
    model = fading.shadowing_covariance_db2(sigma_db, corr_m, lat, lon)
    s = np.empty((n_seeds, 2, lat.size))
    for k in range(n_seeds):
        f = fading.FadingField(scenario(settings(sigma_db=sigma_db, corr_m=corr_m), seed=1000 + k, ids=("a", "b")))
        s[k, 0] = f.shadowing_db("a", lat, lon)
        s[k, 1] = f.shadowing_db("b", lat, lon)
    for t in range(2):
        prod = s[:, t, :, None] * s[:, t, None, :]
        mean = prod.mean(axis=0)
        se = prod.std(axis=0, ddof=1) / math.sqrt(n_seeds)
        assert np.all(se < 0.03 * sigma_db**2), se  # a broken estimator cannot pass by being noisy
        assert np.all(np.abs(mean - model) <= Z * se), (mean - model, se)
    cross = s[:, 0, :, None] * s[:, 1, None, :]
    se = cross.std(axis=0, ddof=1) / math.sqrt(n_seeds)
    assert np.all(np.abs(cross.mean(axis=0)) <= Z * se)


@pytest.mark.parametrize("bad,match", [
    (dict(corr_distance_m=0.0), "corr_distance_m"),
    (dict(corr_distance_m=float("inf")), "corr_distance_m"),
    (dict(lat_deg=[[LAT0]], lon_deg=[[LON0]]), "1-D"),
    (dict(lon_deg=[LON0, LON0]), "same length"),
    (dict(lat_deg=[float("nan")]), "finite"),
])
def test_bad_inputs(bad, match):
    args = dict(corr_distance_m=20.0, lat_deg=[LAT0], lon_deg=[LON0])
    args.update(bad)
    with pytest.raises(ValueError, match=match):
        fading.shadowing_correlation(**args)
    with pytest.raises(ValueError, match="sigma_db"):
        fading.shadowing_covariance_db2(-1.0, 20.0, [LAT0], [LON0])


# --- k_factor_db: .inf --------------------------------------------------------------------------


def test_k_factor_plus_inf_means_no_fast_fading():
    import yaml

    fad = yaml.safe_load("enabled: true\nk_factor_db: .inf\nshadowing_sigma_db: 5\nshadowing_corr_distance_m: 20\n")
    f = fading.FadingField(scenario(fad))
    assert f.settings.k_factor_db == math.inf and f.median_gain == 1.0
    r = np.random.default_rng(5)
    lat, lon = points(r.uniform(-500, 500, 1000), r.uniform(-500, 500, 1000))
    amsl = r.uniform(120, 250, 1000)
    np.testing.assert_array_equal(f.fast_fading_db("a", lat, lon, amsl), np.zeros(1000))
    # Shadowing is unaffected: the same draws as with a finite K (fast fading's stream is separate).
    other = fading.FadingField(scenario(settings(k_factor_db=6.0)))
    np.testing.assert_array_equal(f.shadowing_db("a", lat, lon), other.shadowing_db("a", lat, lon))
    assert fading.rician_median_gain(math.inf) == 1.0


def test_k_factor_nan_still_rejected():
    with pytest.raises(ScenarioError, match="k_factor_db"):
        fading.FadingField(scenario(settings(k_factor_db=math.nan)))
