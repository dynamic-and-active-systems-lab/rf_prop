"""Tests for fading.py and Link.faded_power (task rp1-1; docs/INTERFACES.md section 13).

One test per check in section 13's list, plus the settings, shapes and errors:

1. test_fast_fading_is_rician (Kolmogorov-Smirnov against the noncentral chi-square) and
   test_fast_fading_median_is_zero_db.
2. test_fast_fading_field_correlation_is_sinc, test_fast_fading_power_correlation and
   test_shadowing_correlation_is_exponential.
3. test_shadowing_sigma_and_median.
4. test_same_seed_same_fields, test_adding_a_transmitter_leaves_others_unchanged,
   test_draw_order_and_counts and test_values_are_stable_across_machines.
5. test_disabled_is_bit_for_bit and its neighbors.

Statistical tolerances. Each check compares an estimate with its theoretical value and allows
4 standard errors (a two-sided chance of about 6 in 100,000 that a correct model fails), plus,
where stated, the known bias of a finite sum of waves. Standard errors come from the spread of
the per-seed estimates across independent seeds, so they include the field-to-field variation and
not only the sampling noise within one field; each test also caps the standard error, so a broken
estimator cannot pass by being noisy. The seeds are fixed, so the outcome is the same on every run.

Sizes keep this file to a few seconds. RF_PROP_FADING_TEST_SCALE=10 (an environment variable)
multiplies the number of seeds by 10, and the tolerances tighten with it, for a longer check:
    RF_PROP_FADING_TEST_SCALE=10 python -m pytest tests/test_fading.py
"""

import dataclasses
import math
import os
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import stats

from rf_prop import fading, geometry, link, rng
from rf_prop.scenario import (
    AntennaSpec,
    Bounds,
    ElevationSource,
    PropagationSpec,
    ReceiverSpec,
    ScenarioError,
    ScenarioSpec,
    SiteSpec,
    TransmitterSpec,
    load_scenario,
)
from rf_prop.types import Attitude, GeoPoint

LAT0, LON0 = 54.43, -2.96
ORIGIN = GeoPoint(LAT0, LON0, 0.0)
F_HZ = 173.3e6
WAVELENGTH_M = fading.SPEED_OF_LIGHT_M_PER_S / F_HZ
LEVEL = Attitude(0.0, 0.0, 0.0)
SCALE = int(os.environ.get("RF_PROP_FADING_TEST_SCALE", "1"))
Z = 4.0  # standard errors allowed
DATA = Path(__file__).parent / "data"


def settings(k_factor_db=6.0, sigma_db=5.0, corr_m=20.0, **extra):
    return dict(enabled=True, k_factor_db=k_factor_db, shadowing_sigma_db=sigma_db,
                shadowing_corr_distance_m=corr_m, **extra)


def site(folder=Path("."), sources=()) -> SiteSpec:
    return SiteSpec(
        name="flat", folder=folder, reference=GeoPoint(LAT0, LON0),
        bounds=Bounds(LAT0 - 0.1, LAT0 + 0.1, LON0 - 0.1, LON0 + 0.1),
        elevation_sources=sources, default_elevation=tuple(s.name for s in sources),
        ground_type="medium_dry_ground", ground=None, clutter=None,
    )


def transmitter(tid="a", f_hz=F_HZ) -> TransmitterSpec:
    return TransmitterSpec(id=tid, position=GeoPoint(LAT0, LON0), height_agl_m=0.05, frequency_hz=f_hz, eirp_dbm=-20.0)


def scenario(fad=None, seed=1, ids=("a",), the_site=None, pattern="isotropic") -> ScenarioSpec:
    rx = ReceiverSpec("hf_plus", -160.0, 1.0, AntennaSpec(pattern, "hanging", 0.0))
    return ScenarioSpec(name="t", path=Path("t.yaml"), seed=seed, site=the_site or site(),
                        transmitters=tuple(transmitter(i) for i in ids), receiver=rx,
                        propagation=PropagationSpec(), fading={} if fad is None else fad)


def field(seed=1, ids=("a",), **kw) -> fading.FadingField:
    return fading.FadingField(scenario(settings(**kw), seed=seed, ids=ids))


def to_geo(east, north, up=0.0):
    return geometry.enu_to_geodetic(east, north, up, ORIGIN)


def random_points(r, n, half_width_m=2000.0, up_m=(20.0, 150.0)):
    """n positions spread over a square half_width_m from the reference, as (east, north, up)."""
    return np.stack([r.uniform(-half_width_m, half_width_m, n), r.uniform(-half_width_m, half_width_m, n),
                     r.uniform(*up_m, n)], axis=-1)


def gain(f: fading.FadingField, loss_db):
    """Invert the public loss back to the Rician power gain G."""
    return f.median_gain * 10.0 ** (-np.asarray(loss_db) / 10.0)


def check_mean(per_seed, theory, extra=0.0, se_cap=None, what=""):
    """Mean over seeds within Z standard errors (plus a stated bias allowance) of theory."""
    per_seed = np.asarray(per_seed)
    mean = per_seed.mean(axis=0)
    se = per_seed.std(axis=0, ddof=1) / math.sqrt(per_seed.shape[0])
    if se_cap is not None:
        assert np.all(se < se_cap), f"{what}: standard error {se} above {se_cap}"
    assert np.all(np.abs(mean - theory) <= Z * se + extra), f"{what}: {mean} vs {theory}, se {se}"
    return mean, se


# --- settings -------------------------------------------------------------------------------


def test_no_section_or_disabled_is_off():
    assert not fading.FadingField(scenario(None)).enabled
    assert not fading.FadingField(scenario({"enabled": False})).enabled
    assert not fading.FadingField(scenario({"k_factor_db": 6})).enabled  # enabled defaults to false
    assert field().enabled


def test_example_scenario_placeholder_section_loads_as_off():
    # tests/data/scenarios/example-ponui.yaml has a fading section of {min, max} placeholders
    # and no `enabled`; it must not stop the scenario loading.
    sc = load_scenario(DATA / "scenarios" / "example-ponui.yaml")
    assert not fading.FadingField(sc).enabled


@pytest.mark.parametrize("fad,match", [
    ({"enabled": True, "k_factor_db": 6, "shadowing_sigma_db": 5}, "shadowing_corr_distance_m"),
    ({"enabled": True}, "missing"),
    (dict(settings(), sigma_db=1), "unknown"),
    ({"enabled": False, "k_factr_db": 6}, "unknown"),
    ({"enabled": "yes"}, "enabled"),
    (settings(k_factor_db=math.inf), "k_factor_db"),
    (settings(k_factor_db=math.nan), "k_factor_db"),
    (settings(k_factor_db=True), "k_factor_db"),
    (settings(sigma_db=-1.0), "shadowing_sigma_db"),
    (settings(corr_m=0.0), "shadowing_corr_distance_m"),
    (settings(fast_fading_waves=0), "fast_fading_waves"),
    (settings(shadowing_waves=True), "shadowing_waves"),
    (settings(shadowing_waves=2.5), "shadowing_waves"),
])
def test_bad_settings_rejected(fad, match):
    with pytest.raises(ScenarioError, match=match):
        fading.FadingField(scenario(fad))


def test_yaml_minus_inf_is_rayleigh():
    fad = yaml.safe_load("enabled: true\nk_factor_db: -.inf\nshadowing_sigma_db: 5\nshadowing_corr_distance_m: 20\n")
    f = fading.FadingField(scenario(fad))
    assert f.settings.k_factor_db == -math.inf and f.settings.k_linear == 0.0
    assert f.median_gain == pytest.approx(math.log(2.0), rel=1e-15)


def test_wave_counts_default_and_override():
    assert field().settings.fast_fading_waves == 64 and field().settings.shadowing_waves == 200
    f = field(fast_fading_waves=10, shadowing_waves=30)
    assert f._fast["a"].phase_rad.size == 10 and f._shadow["a"].phase_rad.size == 30


# --- shapes and errors ------------------------------------------------------------------------


def test_broadcast_shapes_and_dtype():
    f = field()
    lat, lon, h = to_geo(np.linspace(-50, 50, 3)[:, None], np.linspace(-50, 50, 4)[None, :], 60.0)
    lat_col = lat[:, :1]  # (3, 1) against (3, 4)
    for out in (f.shadowing_db("a", lat_col, lon), f.fast_fading_db("a", lat_col, lon, 60.0)):
        assert out.shape == (3, 4) and out.dtype == np.float64
    s = f.shadowing_db("a", LAT0, LON0)
    assert isinstance(s, np.ndarray) and s.shape == () and s.dtype == np.float64
    assert f.fast_fading_db("a", LAT0, LON0, 100.0).shape == ()
    # The same as one-at-a-time evaluation, to 1e-9 dB. Not bit for bit: geometry.geodetic_to_enu's
    # matrix product rounds differently for different batch sizes (measured up to 1e-12 m, which
    # moves the losses by up to 5e-11 dB).
    one = [float(f.fast_fading_db("a", la, lo, hh)) for la, lo, hh in zip(lat.ravel(), lon.ravel(), h.ravel())]
    np.testing.assert_allclose(f.fast_fading_db("a", lat, lon, h).ravel(), one, rtol=0, atol=1e-9)
    one = [float(f.shadowing_db("a", la, lo)) for la, lo in zip(lat.ravel(), lon.ravel())]
    np.testing.assert_allclose(f.shadowing_db("a", lat, lon).ravel(), one, rtol=0, atol=1e-9)


def test_disabled_returns_zeros_of_broadcast_shape():
    f = fading.FadingField(scenario(None))
    z = f.fast_fading_db("a", np.zeros((2, 1)) + LAT0, np.zeros(5) + LON0, 50.0)
    assert z.shape == (2, 5) and z.dtype == np.float64 and not z.any()
    assert f.shadowing_db("a", LAT0, LON0).shape == ()


def test_unknown_transmitter_and_bad_positions():
    f = field()
    with pytest.raises(ValueError, match="transmitter_id"):
        f.shadowing_db("nobody", LAT0, LON0)
    with pytest.raises(ValueError, match="transmitter_id"):
        fading.FadingField(scenario(None)).fast_fading_db("nobody", LAT0, LON0, 0.0)
    with pytest.raises(ValueError, match="lat_deg"):
        f.fast_fading_db("a", 91.0, LON0, 0.0)
    with pytest.raises(ValueError, match="amsl_m"):
        f.fast_fading_db("a", LAT0, LON0, np.nan)


def test_fast_fading_varies_with_height():
    """Fast fading uses up as well as east and north (waves from all sides of the sphere)."""
    f = field()
    lat, lon, _ = to_geo(30.0, 40.0)
    ff = f.fast_fading_db("a", lat, lon, np.array([50.0, 50.3, 51.0]))
    assert len(set(ff.tolist())) == 3


# --- the median gain ----------------------------------------------------------------------------


@pytest.mark.parametrize("k_db", [-math.inf, -10.0, 0.0, 6.0, 15.0])
def test_median_gain_against_direct_simulation(k_db):
    """G_median from the noncentral chi-square, against the median of |h|^2 simulated directly
    from the definition, h = sqrt(K/(K+1)) + sqrt(1/(K+1)) (X + jY)/sqrt(2), X and Y standard normal.
    This checks the 2(K+1) scaling independently of scipy's parametrization."""
    k = 0.0 if k_db == -math.inf else 10 ** (k_db / 10)
    r = np.random.default_rng(7)
    n = 400_000
    h = math.sqrt(k / (k + 1)) + math.sqrt(1 / (k + 1)) * (r.standard_normal(n) + 1j * r.standard_normal(n)) / math.sqrt(2)
    g = np.abs(h) ** 2
    gm = fading.rician_median_gain(k)
    # The fraction below the median is binomial: standard error 0.5 / sqrt(n).
    assert abs(np.mean(g < gm) - 0.5) < Z * 0.5 / math.sqrt(n)
    assert np.mean(g) == pytest.approx(1.0, abs=Z * np.std(g) / math.sqrt(n))  # unit mean power


def test_median_gain_limits():
    assert fading.rician_median_gain(0.0) == math.log(2.0)
    assert fading.rician_median_gain(1e-12) == pytest.approx(math.log(2.0), rel=1e-9)
    assert fading.rician_median_gain(1e6) == pytest.approx(1.0, rel=1e-5)
    with pytest.raises(ValueError):
        fading.rician_median_gain(-1.0)


# --- check 1: the fast-fading distribution and its median ---------------------------------------

# How far the power of a 64-wave sum can be from the exact Rician law, as a Kolmogorov-Smirnov
# distance: measured 0.0016 for Rayleigh (2,000,000 sums of 64 random phasors against the
# exponential; sampling floor 0.0006), and smaller for larger K, where the scattered part counts
# less. 0.002 allows it.
FINITE_WAVES_KS = 0.002
KS_POSITIONS = 20_000
KS_SEEDS = 3


@pytest.mark.parametrize("k_db", [-math.inf, 0.0, 6.0, 12.0])
def test_fast_fading_is_rician(k_db):
    """Over many positions, 2(K+1)G follows the noncentral chi-square (2 degrees of freedom,
    noncentrality 2K); for K = -inf, G follows the exponential with mean 1.

    Positions are random over 4 km by 4 km and 130 m of height, so almost no two are within half a
    wavelength (0.87 m) and the samples are close to independent. Threshold: the 0.1% critical
    value of the Kolmogorov-Smirnov distance, 1.95 / sqrt(n), plus the finite-wave allowance."""
    k = 0.0 if k_db == -math.inf else 10 ** (k_db / 10)
    law = stats.expon() if k == 0.0 else stats.ncx2(2, 2.0 * k, scale=1.0 / (2.0 * (k + 1.0)))
    r = np.random.default_rng(11)
    for seed in range(KS_SEEDS):
        x = random_points(r, KS_POSITIONS)
        f = field(seed=seed, k_factor_db=k_db)
        g = gain(f, f.fast_fading_db("a", *to_geo(x[:, 0], x[:, 1], x[:, 2])))
        d = stats.kstest(g, law.cdf).statistic
        assert d < 1.95 / math.sqrt(KS_POSITIONS) + FINITE_WAVES_KS, (seed, d)


@pytest.mark.parametrize("k_db", [-math.inf, 6.0])
def test_fast_fading_median_is_zero_db(k_db):
    """The fraction of positions with a negative loss is 0.5, within Z binomial standard errors
    (0.5 / sqrt(n)) plus 0.002 for the 64-wave sum (measured: it puts 0.4982 of the power below
    ln 2 instead of 0.5, so the median loss is off by about 0.02 dB)."""
    r = np.random.default_rng(12)
    losses = []
    for seed in range(KS_SEEDS):
        x = random_points(r, KS_POSITIONS)
        f = field(seed=100 + seed, k_factor_db=k_db)
        losses.append(f.fast_fading_db("a", *to_geo(x[:, 0], x[:, 1], x[:, 2])))
    loss = np.concatenate(losses)
    assert abs(np.mean(loss < 0.0) - 0.5) < Z * 0.5 / math.sqrt(loss.size) + 0.002
    assert abs(np.median(loss)) < 0.1  # dB; about 0.04 dB standard error at this size


# --- check 2: correlation with distance --------------------------------------------------------

CORR_SEEDS = 100 * SCALE
CORR_PAIRS = 500
# Separations in wavelengths: sin(x)/x is 0.94, 0.64, 0, -0.22 (its minimum, x = 4.49), 0, 0.
FF_SEPARATIONS = np.array([0.1, 0.25, 0.5, 0.715, 1.0, 1.5])


def _fast_pairs(r):
    """Base positions and, for each separation, a partner at that distance in a random 3-D direction."""
    base = random_points(r, CORR_PAIRS)
    d_m = FF_SEPARATIONS * WAVELENGTH_M
    up = r.uniform(-1, 1, (d_m.size, CORR_PAIRS))
    az = r.uniform(0, 2 * np.pi, (d_m.size, CORR_PAIRS))
    hz = np.sqrt(1 - up**2)
    dirs = np.stack([hz * np.sin(az), hz * np.cos(az), up], axis=-1)
    pts = np.concatenate([base[None], base[None] + d_m[:, None, None] * dirs], axis=0)
    return to_geo(pts[..., 0], pts[..., 1], pts[..., 2]), d_m


def _sinc(d_m):
    return np.sinc(2.0 * d_m / WAVELENGTH_M)  # numpy's sinc(t) is sin(pi t)/(pi t); kd = 2 pi d / wavelength


def test_fast_fading_field_correlation_is_sinc():
    """The scattered field s at two positions d apart: the average of s(x) s*(x + d) over positions
    and seeds is sin(kd)/(kd), as section 13 states (Clarke 1968), and its imaginary part is 0.
    s is the internal FadingField._scattered, because the public loss has lost the phase."""
    (lat, lon, h), d_m = _fast_pairs(np.random.default_rng(21))
    per_seed = []
    for seed in range(CORR_SEEDS):
        s = field(seed=seed, k_factor_db=-math.inf)._scattered("a", lat, lon, h)
        per_seed.append(np.mean(s[0] * np.conj(s[1:]), axis=-1))
    per_seed = np.array(per_seed)
    check_mean(per_seed.real, _sinc(d_m), se_cap=0.01, what="Re rho")
    check_mean(per_seed.imag, 0.0, se_cap=0.01, what="Im rho")
    # unit power
    check_mean(np.array([np.mean(np.abs(field(seed=s, k_factor_db=-math.inf)._scattered("a", lat[0], lon[0], h[0])) ** 2)
                         for s in range(20)]), 1.0, se_cap=0.02, what="power")


@pytest.mark.parametrize("k_db", [-math.inf, 6.0])
def test_fast_fading_power_correlation(k_db):
    """The correlation coefficient of the power gain G recovered from the public loss. With
    rho = sin(kd)/(kd) and N waves it is ((1 - 1/N) rho^2 + 2K rho) / ((1 - 1/N) + 2K): for
    G = |a + b s|^2, cov = b^4 (1 - 1/N) rho^2 + 2 a^2 b^2 rho and var = b^4 (1 - 1/N) + 2 a^2 b^2
    (the 1/N is the fourth moment of a finite sum of unit phasors). For Rayleigh it is rho^2."""
    (lat, lon, h), d_m = _fast_pairs(np.random.default_rng(22))
    k = 0.0 if k_db == -math.inf else 10 ** (k_db / 10)
    n = fading.DEFAULT_FAST_FADING_WAVES
    rho = _sinc(d_m)
    theory = ((1 - 1 / n) * rho**2 + 2 * k * rho) / ((1 - 1 / n) + 2 * k)
    per_seed = []
    for seed in range(CORR_SEEDS):
        f = field(seed=seed, k_factor_db=k_db)
        g = gain(f, f.fast_fading_db("a", lat, lon, h))
        per_seed.append([np.corrcoef(g[0], g[i])[0, 1] for i in range(1, d_m.size + 1)])
    check_mean(per_seed, theory, se_cap=0.01, what=f"power correlation K={k_db} dB")


SH_SEEDS = 300 * SCALE
SH_SEPARATIONS_M = np.array([2.0, 5.0, 20.0, 40.0, 80.0])
SIGMA_DB = 5.0
CORR_M = 20.0


def test_shadowing_correlation_is_exponential():
    """The average of S(x) S(x + d) / sigma^2 over positions and seeds is exp(-d / d_c)
    (Gudmundson 1991), d horizontal in a random direction, d_c = 20 m."""
    r = np.random.default_rng(31)
    base = r.uniform(-3000, 3000, (CORR_PAIRS, 2))
    az = r.uniform(0, 2 * np.pi, (SH_SEPARATIONS_M.size, CORR_PAIRS))
    pts = np.concatenate([base[None], base[None] + SH_SEPARATIONS_M[:, None, None] * np.stack([np.sin(az), np.cos(az)], -1)])
    lat, lon, _ = to_geo(pts[..., 0], pts[..., 1])
    per_seed = []
    for seed in range(SH_SEEDS):
        v = field(seed=seed, sigma_db=SIGMA_DB, corr_m=CORR_M).shadowing_db("a", lat, lon)
        per_seed.append(np.mean(v[0] * v[1:], axis=-1) / SIGMA_DB**2)
    check_mean(per_seed, np.exp(-SH_SEPARATIONS_M / CORR_M), se_cap=0.012, what="shadowing correlation")


# --- check 3: shadowing's standard deviation, median and distribution ----------------------------


def test_shadowing_sigma_and_median():
    """Over positions and seeds: the mean square is sigma^2, the fraction below 0 dB is 0.5 and the
    values are normal with standard deviation sigma (Kolmogorov-Smirnov, 0.1% critical value).
    Points are 5 km apart at most and 1 km apart at least for the normality test, so they are
    effectively independent (correlation exp(-50) at 1 km)."""
    r = np.random.default_rng(41)
    lat, lon, _ = to_geo(r.uniform(-3000, 3000, 1000), r.uniform(-3000, 3000, 1000))
    grid = np.arange(5) * 1000.0
    glat, glon, _ = to_geo(*(a.ravel() for a in np.meshgrid(grid, grid)))  # 25 points 1 km apart
    mean_sq, below, spread = [], [], []
    for seed in range(200 * SCALE):
        f = field(seed=seed, sigma_db=SIGMA_DB, corr_m=CORR_M)
        v = f.shadowing_db("a", lat, lon)
        mean_sq.append(np.mean(v**2))
        below.append(np.mean(v < 0.0))
        spread.append(f.shadowing_db("a", glat, glon))
    var, _ = check_mean(mean_sq, SIGMA_DB**2, se_cap=0.03 * SIGMA_DB**2, what="variance")
    check_mean(below, 0.5, se_cap=0.02, what="fraction below 0 dB")
    pooled = np.concatenate(spread)
    d = stats.kstest(pooled, stats.norm(scale=SIGMA_DB).cdf).statistic
    assert d < 1.95 / math.sqrt(pooled.size), d
    assert abs(math.sqrt(var) - SIGMA_DB) < 0.1  # dB, from the variance check above


def test_shadowing_sigma_zero_is_zero():
    f = field(sigma_db=0.0)
    lat, lon, _ = to_geo(np.arange(10.0), np.arange(10.0))
    assert not f.shadowing_db("a", lat, lon).any()


# --- check 4: reproducibility ------------------------------------------------------------------


def _probe():
    r = np.random.default_rng(51)
    x = random_points(r, 50)
    return to_geo(x[:, 0], x[:, 1], x[:, 2])


def test_same_seed_same_fields():
    lat, lon, h = _probe()
    a, b, c = field(seed=5, ids=("a", "b")), field(seed=5, ids=("a", "b")), field(seed=6, ids=("a", "b"))
    for tid in ("a", "b"):
        assert np.array_equal(a.shadowing_db(tid, lat, lon), b.shadowing_db(tid, lat, lon))
        assert np.array_equal(a.fast_fading_db(tid, lat, lon, h), b.fast_fading_db(tid, lat, lon, h))
        assert not np.any(a.shadowing_db(tid, lat, lon) == c.shadowing_db(tid, lat, lon))
        assert not np.any(a.fast_fading_db(tid, lat, lon, h) == c.fast_fading_db(tid, lat, lon, h))
    # each transmitter gets its own field
    assert not np.any(a.shadowing_db("a", lat, lon) == a.shadowing_db("b", lat, lon))
    assert not np.any(a.fast_fading_db("a", lat, lon, h) == a.fast_fading_db("b", lat, lon, h))
    # the same position again gives the same value (a hovering or returning platform)
    assert np.array_equal(a.fast_fading_db("a", lat, lon, h), a.fast_fading_db("a", lat, lon, h))


def test_adding_a_transmitter_leaves_others_unchanged():
    lat, lon, h = _probe()
    two, three = field(seed=9, ids=("a", "b")), field(seed=9, ids=("a", "b", "c"))
    for tid in ("a", "b"):
        assert np.array_equal(two.shadowing_db(tid, lat, lon), three.shadowing_db(tid, lat, lon))
        assert np.array_equal(two.fast_fading_db(tid, lat, lon, h), three.fast_fading_db(tid, lat, lon, h))


def test_draw_order_and_counts():
    """Section 13: per transmitter, in the scenario's order, N directions then N phases from
    fast_fading, and N lengths, N directions and N phases from shadowing (module docstring for the
    exact layout). Rebuilt here from the streams themselves for the second transmitter."""
    nf, ns = 7, 11
    f = field(seed=3, ids=("a", "b"), fast_fading_waves=nf, shadowing_waves=ns)
    g = rng.stream(3, "fast_fading")
    g.random(3 * nf)  # transmitter a: (N, 2) directions and N phases
    uv, ph = g.random((nf, 2)), g.random(nf)
    kb = f._fast["b"]
    assert np.array_equal(kb.phase_rad, 2 * np.pi * ph)
    assert np.allclose(kb.k_rad_per_m[:, 2], (2 * np.pi / WAVELENGTH_M) * (2 * uv[:, 0] - 1), rtol=0, atol=1e-12)
    assert np.allclose(np.linalg.norm(kb.k_rad_per_m, axis=1), 2 * np.pi / WAVELENGTH_M, rtol=1e-12)
    g = rng.stream(3, "shadowing")
    g.random(3 * ns)  # transmitter a: lengths, directions, phases
    u, v, w = g.random(ns), g.random(ns), g.random(ns)
    sb = f._shadow["b"]
    assert np.array_equal(sb.phase_rad, 2 * np.pi * w)
    assert np.allclose(np.linalg.norm(sb.k_rad_per_m, axis=1), np.sqrt((1 - u) ** -2 - 1) / CORR_M, rtol=1e-12)
    assert np.allclose(np.arctan2(sb.k_rad_per_m[:, 0], sb.k_rad_per_m[:, 1]) % (2 * np.pi), 2 * np.pi * v, atol=1e-9)


# Values from this code on 2026-12-16 (numpy 2, macOS, arm64). The streams are PCG64 seeded through
# SeedSequence and read with Generator.random, which numpy keeps stable, so another machine must
# give the same numbers to rounding (1e-9 dB here).
GOLDEN_EAST_M = np.array([0.0, 7.5, 150.0, -1234.5])
GOLDEN_NORTH_M = np.array([0.0, -3.0, 40.0, 987.6])
GOLDEN_UP_M = np.array([100.0, 61.2, 80.0, 30.0])
GOLDEN_SHADOWING_DB = np.array([8.013241080255, 2.535322744482, -1.058027128473, 4.193677902036])
GOLDEN_FAST_FADING_DB = np.array([4.367976447915, 2.502492950787, 0.58215323674, -0.337023605274])


def test_values_are_stable_across_machines():
    f = field(seed=12345, k_factor_db=6.0, sigma_db=5.0, corr_m=20.0)
    lat, lon, h = to_geo(GOLDEN_EAST_M, GOLDEN_NORTH_M, GOLDEN_UP_M)
    np.testing.assert_allclose(f.shadowing_db("a", lat, lon), GOLDEN_SHADOWING_DB, rtol=0, atol=1e-9)
    np.testing.assert_allclose(f.fast_fading_db("a", lat, lon, h), GOLDEN_FAST_FADING_DB, rtol=0, atol=1e-9)


# --- check 5 and the link ------------------------------------------------------------------------

def flat_site(tmp_path: Path, height_m=100.0) -> SiteSpec:
    import rasterio
    from rasterio.transform import from_origin

    d = 1.0 / 3600.0
    n = 600
    west, north = LON0 - 0.08, LAT0 + 0.08
    path = tmp_path / "flat.tif"
    with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(west, north, d, d)) as dst:
        dst.write(np.full((n, n), height_m, dtype="float32"), 1)
    return site(tmp_path, (ElevationSource("flat", "file", path, "egm2008", "bare_earth"),))


def platform_at(east_m, north_m, agl_m, ground_m=100.0) -> GeoPoint:
    lat, lon, _ = to_geo(east_m, north_m)
    return GeoPoint(float(lat), float(lon), ground_m + agl_m)


PLATFORMS = [(30.0, 40.0, 20.0), (-180.0, 90.0, 60.0), (350.0, -200.0, 100.0), (900.0, 600.0, 120.0)]


def _same(a: link.LinkResult, b: link.LinkResult) -> bool:
    """Every field identical, bit for bit (NaN equal to NaN)."""
    for name in a.__dataclass_fields__:
        x, y = getattr(a, name), getattr(b, name)
        if isinstance(x, float) and math.isnan(x):
            if not (isinstance(y, float) and math.isnan(y)):
                return False
        elif x != y:
            return False
    return True


def test_disabled_is_bit_for_bit(tmp_path):
    """Check 5. With fading off, faded_power gives exactly received_power's result, with
    shadowing_db = fading_db = 0.0 and faded_power_dbm = received_power_dbm; and turning fading on
    does not change received_power at all."""
    the_site = flat_site(tmp_path)
    off = link.Link(scenario(None, the_site=the_site))
    on = link.Link(scenario(settings(), the_site=the_site), dem=off.dem)
    tx = off.scenario.transmitters[0]
    for e, n, agl in PLATFORMS:
        p = platform_at(e, n, agl)
        median = off.received_power(tx, p, LEVEL)
        faded = off.faded_power(tx, p, LEVEL)
        assert _same(median, faded)
        assert faded.shadowing_db == 0.0 and faded.fading_db == 0.0
        assert faded.faded_power_dbm == faded.received_power_dbm
        assert _same(on.received_power(tx, p, LEVEL), median)


def test_faded_power_uses_the_platform_position(tmp_path):
    the_site = flat_site(tmp_path)
    sc = scenario(settings(), seed=77, the_site=the_site)
    lk = link.Link(sc)
    fields = fading.FadingField(sc)
    tx = sc.transmitters[0]
    for e, n, agl in PLATFORMS:
        p = platform_at(e, n, agl)
        r = lk.faded_power(tx, p, LEVEL)
        assert _same(dataclasses.replace(r, shadowing_db=0.0, fading_db=0.0), lk.received_power(tx, p, LEVEL))
        assert r.shadowing_db == float(fields.shadowing_db("a", p.lat_deg, p.lon_deg))
        assert r.fading_db == float(fields.fast_fading_db("a", p.lat_deg, p.lon_deg, p.amsl_m))
        assert r.faded_power_dbm == r.received_power_dbm - r.shadowing_db - r.fading_db
        assert r.shadowing_db != 0.0 and r.fading_db != 0.0


def test_faded_power_position_is_reported_not_antenna(tmp_path):
    the_site = flat_site(tmp_path)
    base = scenario(settings(), seed=78, the_site=the_site)
    dropped = dataclasses.replace(base, receiver=dataclasses.replace(
        base.receiver, antenna=dataclasses.replace(base.receiver.antenna, height_below_platform_m=4.6)))
    lk = link.Link(dropped)
    p = platform_at(120.0, 50.0, 40.0)
    r = lk.faded_power(dropped.transmitters[0], p, LEVEL)
    assert r.fading_db == float(fading.FadingField(dropped).fast_fading_db("a", p.lat_deg, p.lon_deg, p.amsl_m))


def test_minus_inf_median_stays_minus_inf(tmp_path):
    """A half-wave dipole hanging straight down has a null below it (contract section 6, rule 8)."""
    the_site = flat_site(tmp_path)
    sc = scenario(settings(), the_site=the_site, pattern="half_wave_dipole")
    tx = sc.transmitters[0]
    r = link.Link(sc).faded_power(tx, GeoPoint(LAT0, LON0, 100.0 + 50.0), LEVEL)
    assert r.received_power_dbm == -math.inf
    assert r.faded_power_dbm == -math.inf
