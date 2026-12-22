"""Tests for transmitter_pattern.py and the pattern in Link.faded_power (task rp3-1;
docs/INTERFACES.md section 15).

One or more tests per item of section 15's list of checks:

- the formula against a hand computation: test_formula_against_hand_computation;
- zero mean over azimuth: test_zero_mean_over_azimuth;
- exact peak-to-peak for drawn patterns: test_drawn_peak_to_peak_is_exact;
- the slope bound: test_slope_bound;
- continuity and the taper at the band edges and at 90 degrees: test_taper_values_at_the_edges,
  test_weight_is_continuous and test_pattern_is_zero_straight_up_and_down;
- same seed same patterns, a different seed different ones: test_same_seed_same_patterns;
- adding, removing or reordering transmitters: test_other_transmitters_unchanged;
- changing harmonics or peak_to_peak_db keeps the directions: test_harmonics_and_size_keep_directions;
- per-transmitter overrides and enabled false: test_per_transmitter_overrides and
  test_transmitter_block_ignored_while_section_off;
- measured reproduced exactly: test_measured_reproduced_exactly (and it draws nothing);
- section absent or disabled, every existing result bit for bit: test_absent_or_disabled_is_bit_for_bit.

Plus the draw layout, values fixed across machines, the link's geometry, settings and errors.

Tolerances come from the arithmetic, not from fitting. Quantities that are exact in real numbers
(a zero mean, a set range, a weight of 1 or 0) are checked to a few hundred times the float64
rounding of the sums involved: terms of at most about 10 dB, summed 1440 times, carry an
error near 1440 * 10 * 1.1e-16 = 1.6e-12 dB, so 1e-10 dB. Bounds (the slope, the range off the
0.25-degree grid, the earth-curvature error of the link's geometry) are checked against the bound
itself, with the same allowance for rounding.
"""

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from rf_prop import geometry, link, rng, transmitter_pattern as tp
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
    scenario_from_dict,
)
from rf_prop.types import Attitude, GeoPoint

LAT0, LON0 = 54.43, -2.96
ORIGIN = GeoPoint(LAT0, LON0, 0.0)
F_HZ = 173.3e6
LEVEL = Attitude(0.0, 0.0, 0.0)
DATA = Path(__file__).parent / "data"
EARTH_RADIUS_M = 6_371_000.0  # mean radius, for the size of the curvature term only
ROUNDING_DB = 1e-10  # see the module docstring


def site(folder=Path("."), sources=()) -> SiteSpec:
    return SiteSpec(
        name="flat", folder=folder, reference=GeoPoint(LAT0, LON0),
        bounds=Bounds(LAT0 - 0.1, LAT0 + 0.1, LON0 - 0.1, LON0 + 0.1),
        elevation_sources=sources, default_elevation=tuple(s.name for s in sources),
        ground_type="medium_dry_ground", ground=None, clutter=None,
    )


def transmitter(tid="a", pattern=None) -> TransmitterSpec:
    return TransmitterSpec(id=tid, position=GeoPoint(LAT0, LON0), height_agl_m=0.05, frequency_hz=F_HZ,
                           eirp_dbm=-20.0, pattern=pattern)


def scenario(section=None, seed=1, ids=("a",), blocks=None, the_site=None, drop_m=0.0) -> ScenarioSpec:
    blocks = blocks or {}
    rx = ReceiverSpec("r", -160.0, 1.0, AntennaSpec("isotropic", "hanging", drop_m))
    return ScenarioSpec(name="t", path=Path("t.yaml"), seed=seed, site=the_site or site(),
                        transmitters=tuple(transmitter(i, blocks.get(i)) for i in ids), receiver=rx,
                        propagation=PropagationSpec(), transmitter_pattern={} if section is None else section)


def on(**kw):
    return {"enabled": True, "peak_to_peak_db": 10.0, **kw}


def patterns(section=None, **kw) -> tp.TransmitterPattern:
    return tp.TransmitterPattern(scenario(on() if section is None else section, **kw))


GRID = np.arange(1440) * 0.25
FINE = np.arange(360_000) * 0.001


# --- the formula ----------------------------------------------------------------------------------

def test_formula_against_hand_computation():
    """pattern_db = -w(e) sum a_m cos(m (az - phi_m)), worked by hand for one measured pattern."""
    measured = [{"order": 1, "amplitude_db": 5.0, "strongest_azimuth_deg": 16},
                {"order": 2, "amplitude_db": 2.0, "strongest_azimuth_deg": 100}]
    p = patterns(blocks={"a": {"measured": measured}})
    # az 40, e 30 (inside the band, w = 1): 5 cos(24 deg) + 2 cos(-120 deg) = 4.567727288213 - 1.
    full = -(5.0 * 0.9135454576426009 + 2.0 * -0.5)
    assert p.pattern_db("a", 40.0, 30.0) == pytest.approx(full, abs=1e-12)
    # Halfway into either taper (85 and -5 degrees, band 0 to 80, taper 10): w = cos^2(45 deg) = 1/2.
    assert p.pattern_db("a", 40.0, 85.0) == pytest.approx(full / 2, abs=1e-12)
    assert p.pattern_db("a", 40.0, -5.0) == pytest.approx(full / 2, abs=1e-12)
    # A quarter of the way in: cos^2(22.5 deg) = (1 + cos 45 deg) / 2.
    assert p.pattern_db("a", 40.0, 82.5) == pytest.approx(full * (1 + math.sqrt(0.5)) / 2, abs=1e-12)
    # Toward the strongest first harmonic the loss is negative: the transmitter is stronger there.
    assert p.pattern_db("a", 16.0, 30.0) == pytest.approx(-(5.0 + 2.0 * math.cos(math.radians(2 * -84))), abs=1e-12)


@pytest.mark.parametrize("harmonics", [1, 2, 3, 4])
def test_zero_mean_over_azimuth(harmonics):
    for seed in range(20):
        p = patterns(on(harmonics=harmonics), seed=seed)
        # A uniform grid of 1440 points sums cos(m x) to 0 exactly for m = 1..4.
        assert abs(p.pattern_db("a", GRID, 45.0).mean()) < ROUNDING_DB


@pytest.mark.parametrize("harmonics", [1, 2, 3, 4])
@pytest.mark.parametrize("p2p_db", [0.5, 10.0, 25.0])
def test_drawn_peak_to_peak_is_exact(harmonics, p2p_db):
    """On the 0.25-degree grid the range is the set size. Off the grid it can only be larger, by at
    most the grid's sampling error at the maximum and at the minimum: each is within h/2 of a grid
    point and the curvature is at most sum m^2 a_m, so each side loses at most
    sum m^2 a_m (h/2)^2 / 2, with h = 0.25 degrees in radians."""
    for seed in range(10):
        p = patterns(on(harmonics=harmonics, peak_to_peak_db=p2p_db), seed=seed)
        g = p.pattern_db("a", GRID, 10.0)
        assert g.max() - g.min() == pytest.approx(p2p_db, abs=ROUNDING_DB)
        f = p.pattern_db("a", FINE, 10.0)
        h = p.harmonics("a")
        assert len(h) == harmonics and [m for m, _, _ in h] == list(range(1, harmonics + 1))
        curvature = sum(m * m * a for m, a, _ in h)
        excess = 2 * curvature * (math.radians(0.25) / 2) ** 2 / 2
        assert p2p_db - ROUNDING_DB <= f.max() - f.min() <= p2p_db + excess + ROUNDING_DB


@pytest.mark.parametrize("harmonics", [1, 2, 4])
def test_slope_bound(harmonics):
    """|d pattern / d az| <= sum m a_m dB per radian. Difference quotients over 0.001 degrees are
    values of the derivative somewhere in between (mean value theorem), so the bound holds for
    them too, up to rounding: a difference of two values near 10 dB carries about 4e-15 dB, divided
    by 1.7e-5 rad, so about 1e-9 dB per radian is allowed."""
    for seed in range(10):
        p = patterns(on(harmonics=harmonics), seed=seed)
        f = p.pattern_db("a", np.append(FINE, 360.0), 20.0)
        slope = np.abs(np.diff(f)) / math.radians(0.001)
        bound = sum(m * a for m, a, _ in p.harmonics("a"))
        assert slope.max() <= bound + 1e-9
        assert slope.max() > 0.9 * bound / harmonics  # not vacuous: a real slope is measured


# --- the elevation weight -------------------------------------------------------------------------

@pytest.mark.parametrize("low,high,taper", [(0.0, 80.0, 10.0), (55.0, 80.0, 10.0), (55.0, 85.0, 5.0), (-20.0, 60.0, 3.0)])
def test_taper_values_at_the_edges(low, high, taper):
    w = lambda e: float(tp.elevation_weight(e, low, high, taper))  # noqa: E731
    assert w(low) == 1.0 and w(high) == 1.0 and w((low + high) / 2) == 1.0
    assert w(high + taper) == 0.0 and w(low - taper) == 0.0
    assert w(min(90.0, high + taper + 1)) == 0.0 and w(max(-90.0, low - taper - 1)) == 0.0
    assert w(high + taper / 2) == pytest.approx(0.5, abs=1e-15)
    assert w(low - taper / 2) == pytest.approx(0.5, abs=1e-15)
    e = np.linspace(high, high + taper, 101)
    assert np.all(np.diff(tp.elevation_weight(e, low, high, taper)) <= 0.0)  # falls steadily


def test_weight_is_continuous():
    """d/de cos^2(90 deg x) with x = (e - edge) / taper is at most pi / (2 taper) per degree, so
    neighbors delta apart differ by at most pi delta / (2 taper), at the band's edges included."""
    low, high, taper = 55.0, 80.0, 10.0
    delta = 1e-3
    e = np.linspace(-90.0, 90.0, 180_001)
    w = tp.elevation_weight(e, low, high, taper)
    jump = np.abs(np.diff(w))
    assert jump.max() <= math.pi * delta / (2 * taper) * (1 + 1e-9)
    # and the pattern itself, at the strongest azimuth, is continuous the same way
    p = patterns(on(elevation_low_deg=low, elevation_high_deg=high, taper_deg=taper), seed=3)
    f = p.pattern_db("a", p.harmonics("a")[0][2], e)
    size = np.abs(p.pattern_db("a", GRID, 70.0)).max()
    assert np.abs(np.diff(f)).max() <= size * math.pi * delta / (2 * taper) * (1 + 1e-9) + ROUNDING_DB


def test_pattern_is_zero_straight_up_and_down():
    for section in (on(), on(elevation_high_deg=85.0, taper_deg=5.0), on(elevation_low_deg=-80.0)):
        p = patterns(section, seed=4)
        assert np.all(p.pattern_db("a", GRID, 90.0) == 0.0)
        if section.get("elevation_low_deg") == -80.0:
            assert np.all(p.pattern_db("a", GRID, -90.0) == 0.0)
    # Default band 0 to 80: below the transmitter's horizon the term fades out by -10 degrees.
    p = patterns(on(), seed=4)
    assert np.all(p.pattern_db("a", GRID, -10.0) == 0.0)
    assert np.any(p.pattern_db("a", GRID, -5.0) != 0.0)


# --- random draws ---------------------------------------------------------------------------------

def test_draw_layout():
    """Section 15: four complex coefficients from tx_pattern/<id>, standard_normal((4, 2)), row m-1
    giving x_m + j y_m; phi_m = arg(c_m) as a compass direction; a_m proportional to |c_m|."""
    p = patterns(on(harmonics=4), seed=7, ids=("a", "b"))
    z = rng.stream(7, "tx_pattern/b").standard_normal((4, 2))
    c = z[:, 0] + 1j * z[:, 1]
    h = p.harmonics("b")
    phi = np.mod(np.degrees(np.arctan2(z[:, 1], z[:, 0])), 360.0)
    assert np.allclose([x[2] for x in h], phi, rtol=0, atol=1e-12)
    a = np.array([x[1] for x in h])
    assert np.allclose(a / a[0], np.abs(c) / abs(c[0]), rtol=1e-12)


def test_same_seed_same_patterns():
    a, b, c = (patterns(seed=s, ids=("a", "b")) for s in (5, 5, 6))
    for tid in ("a", "b"):
        assert a.harmonics(tid) == b.harmonics(tid)
        assert np.array_equal(a.pattern_db(tid, GRID, 40.0), b.pattern_db(tid, GRID, 40.0))
        assert all(x != y for x, y in zip(a.harmonics(tid), c.harmonics(tid)))
    assert a.harmonics("a") != a.harmonics("b")  # each transmitter its own pattern


def test_other_transmitters_unchanged():
    base = patterns(seed=9, ids=("a", "b", "c"))
    for ids in (("a", "b"), ("c", "b", "a"), ("b",), ("x", "a", "y", "c", "b")):
        other = patterns(seed=9, ids=ids)
        for tid in set(ids) & {"a", "b", "c"}:
            assert other.harmonics(tid) == base.harmonics(tid), (ids, tid)


def test_harmonics_and_size_keep_directions():
    ref = patterns(on(harmonics=4, peak_to_peak_db=10.0), seed=11).harmonics("a")
    for m in (1, 2, 3, 4):
        for size in (1.0, 10.0, 30.0):
            h = patterns(on(harmonics=m, peak_to_peak_db=size), seed=11).harmonics("a")
            assert [x[2] for x in h] == [x[2] for x in ref[:m]]  # the same directions, exactly
            # and the same split between harmonics
            assert np.allclose([x[1] / h[0][1] for x in h], [x[1] / ref[0][1] for x in ref[:m]], rtol=1e-12)


# Values from this code on 2026-12-21 (numpy 2, macOS, arm64). The stream is PCG64 through
# SeedSequence, read with Generator.standard_normal, which numpy keeps stable across machines.
GOLDEN_AZ = np.array([0.0, 16.0, 90.0, 200.0, 311.5])
GOLDEN_EL = np.array([30.0, 60.0, 84.0, -3.0, 75.0])
GOLDEN_PATTERN_DB = np.array([1.185324354052, 2.811297971027, -0.969090637723, 1.542951754938, -2.030956531483])


def test_values_are_stable_across_machines():
    p = patterns(on(), seed=12345)
    np.testing.assert_allclose(p.pattern_db("a", GOLDEN_AZ, GOLDEN_EL), GOLDEN_PATTERN_DB, rtol=0, atol=1e-9)


# --- per-transmitter settings ---------------------------------------------------------------------

def test_per_transmitter_overrides():
    blocks = {
        "a": {"enabled": False},
        "b": {"peak_to_peak_db": 4.0, "harmonics": 3, "elevation_low_deg": 55, "elevation_high_deg": 80},
    }
    p = patterns(on(harmonics=2), seed=13, ids=("a", "b", "c"), blocks=blocks)
    assert p.enabled
    assert p.harmonics("a") == []
    assert np.array_equal(p.pattern_db("a", GRID, 40.0), np.zeros(GRID.shape))
    sb, sc = p.settings("b"), p.settings("c")
    assert (sb.elevation_low_deg, sb.elevation_high_deg, sb.taper_deg) == (55.0, 80.0, 10.0)
    assert (sc.elevation_low_deg, sc.elevation_high_deg, sc.taper_deg) == (0.0, 80.0, 10.0)
    gb, gc = p.pattern_db("b", GRID, 60.0), p.pattern_db("c", GRID, 60.0)
    assert len(p.harmonics("b")) == 3 and gb.max() - gb.min() == pytest.approx(4.0, abs=ROUNDING_DB)
    assert len(p.harmonics("c")) == 2 and gc.max() - gc.min() == pytest.approx(10.0, abs=ROUNDING_DB)
    assert np.all(p.pattern_db("b", GRID, 40.0) == 0.0)  # below b's band (55 - 10 = 45)
    # A transmitter's peak_to_peak_db alone is enough when the section has none.
    q = tp.TransmitterPattern(scenario({"enabled": True}, ids=("a",), blocks={"a": {"peak_to_peak_db": 6.0}}))
    g = q.pattern_db("a", GRID, 10.0)
    assert g.max() - g.min() == pytest.approx(6.0, abs=ROUNDING_DB)


def test_transmitter_block_ignored_while_section_off():
    for section in (None, {"enabled": False}, {"enabled": False, "peak_to_peak_db": 10}):
        p = tp.TransmitterPattern(scenario(section, blocks={"a": {"peak_to_peak_db": 10.0}}))
        assert not p.enabled and p.harmonics("a") == []
        out = p.pattern_db("a", np.zeros((3, 1)), np.zeros(4))
        assert out.shape == (3, 4) and out.dtype == np.float64 and not out.any()


def test_measured_reproduced_exactly(monkeypatch):
    measured = [{"order": 3, "amplitude_db": 1.25, "strongest_azimuth_deg": 200.5},
                {"order": 1, "amplitude_db": 5.0, "strongest_azimuth_deg": 16}]
    asked = []
    real = rng.stream
    monkeypatch.setattr(rng, "stream", lambda seed, name: asked.append(name) or real(seed, name))
    p = patterns(on(harmonics=4), ids=("a", "b"), blocks={"a": {"measured": measured, "elevation_high_deg": 85,
                                                                  "taper_deg": 5}})
    assert asked == ["tx_pattern/b"]  # the measured transmitter draws nothing
    assert p.harmonics("a") == [(1, 5.0, 16.0), (3, 1.25, 200.5)]
    assert p.settings("a").measured and not p.settings("b").measured
    want = -(5.0 * np.cos(np.radians(GRID - 16.0)) + 1.25 * np.cos(3 * np.radians(GRID - 200.5)))
    assert np.allclose(p.pattern_db("a", GRID, 50.0), want, rtol=0, atol=1e-12)
    assert np.all(p.pattern_db("a", GRID, 85.0) == p.pattern_db("a", GRID, 50.0))  # band to 85


# --- settings and errors --------------------------------------------------------------------------

@pytest.mark.parametrize("section,blocks,match", [
    ({"enabled": True, "peak_to_peak_db": 10, "size_db": 3}, {}, "unknown key"),
    ({"enabled": False, "size_db": 3}, {}, "unknown key"),
    ({"enabled": "yes"}, {}, "enabled"),
    (on(harmonics=0), {}, "harmonics"),
    (on(harmonics=5), {}, "harmonics"),
    (on(harmonics=True), {}, "harmonics"),
    (on(harmonics=2.0), {}, "harmonics"),
    ({"enabled": True, "peak_to_peak_db": -1}, {}, "peak_to_peak_db"),
    ({"enabled": True, "peak_to_peak_db": float("nan")}, {}, "peak_to_peak_db"),
    (on(elevation_high_deg=85), {}, "may not exceed 90"),
    (on(taper_deg=0), {}, "taper_deg"),
    (on(elevation_low_deg=-85), {}, "below -90"),
    (on(elevation_low_deg=60, elevation_high_deg=50), {}, "may not exceed elevation_high_deg"),
    ({"enabled": True}, {}, "'a'.*no peak_to_peak_db"),
    (on(), {"a": {"wobble": 1}}, "unknown key"),
    ({"enabled": False}, {"a": {"wobble": 1}}, "unknown key"),
    (on(), {"a": {"enabled": 1}}, "enabled"),
    (on(), {"a": {"elevation_high_deg": 82}}, "may not exceed 90"),
    (on(), {"a": {"measured": []}}, "non-empty"),
    (on(), {"a": {"measured": [{"order": 5, "amplitude_db": 1, "strongest_azimuth_deg": 0}]}}, "order"),
    (on(), {"a": {"measured": [{"order": 1, "amplitude_db": -1, "strongest_azimuth_deg": 0}]}}, "amplitude_db"),
    (on(), {"a": {"measured": [{"order": 1, "amplitude_db": 1}]}}, "missing"),
    (on(), {"a": {"measured": [{"order": 1, "amplitude_db": 1, "strongest_azimuth_deg": 0, "x": 1}]}}, "unknown key"),
    (on(), {"a": {"measured": [{"order": 2, "amplitude_db": 1, "strongest_azimuth_deg": 0},
                               {"order": 2, "amplitude_db": 2, "strongest_azimuth_deg": 9}]}}, "at most once"),
])
def test_bad_settings_rejected(section, blocks, match):
    with pytest.raises(ScenarioError, match=match):
        tp.TransmitterPattern(scenario(section, ids=("a", "b"), blocks=blocks))


def test_missing_size_names_the_transmitter():
    with pytest.raises(ScenarioError, match="'b'"):
        tp.TransmitterPattern(scenario({"enabled": True}, ids=("a", "b"), blocks={"a": {"peak_to_peak_db": 3}}))
    # a measured list, or the transmitter's pattern off, needs no size
    m = [{"order": 1, "amplitude_db": 1, "strongest_azimuth_deg": 0}]
    tp.TransmitterPattern(scenario({"enabled": True}, ids=("a", "b"), blocks={"a": {"measured": m}, "b": {"enabled": False}}))


def test_shapes_and_bad_arguments():
    p = patterns(seed=2)
    assert p.pattern_db("a", 10.0, 20.0).shape == ()
    out = p.pattern_db("a", np.zeros((2, 1, 5)), np.zeros((3, 1)))
    assert out.shape == (2, 3, 5) and out.dtype == np.float64
    with pytest.raises(ValueError, match="elevation_deg"):
        p.pattern_db("a", 0.0, 90.5)
    with pytest.raises(ValueError, match="'z'"):
        p.pattern_db("z", 0.0, 0.0)
    with pytest.raises(ValueError, match="'z'"):
        p.harmonics("z")


def test_scenario_files_read_the_section(tmp_path):
    path = DATA / "scenarios" / "example-ponui.yaml"
    sc = load_scenario(path)
    assert sc.transmitter_pattern["enabled"] is False and sc.transmitters[0].pattern == {"enabled": True, "peak_to_peak_db": 10}
    assert not tp.TransmitterPattern(sc).enabled
    d = yaml.safe_load(path.read_text())
    d["transmitter_pattern"]["enabled"] = True
    d["transmitters"][0]["pattern"] = {"measured": [{"order": 1, "amplitude_db": 5.0, "strongest_azimuth_deg": 16}]}
    p = tp.TransmitterPattern(scenario_from_dict(d, path))
    assert p.harmonics("kiwi-1") == [(1, 5.0, 16.0)]
    d["transmitters"][0]["pattern"] = "strong"
    with pytest.raises(ScenarioError, match="pattern"):
        scenario_from_dict(d, path)
    del d["transmitters"][0]["pattern"]
    sc = scenario_from_dict(d, path)
    assert sc.transmitters[0].pattern is None and len(tp.TransmitterPattern(sc).harmonics("kiwi-1")) == 2
    d["transmitter_pattern"] = {"enabled": True, "peak_to_peak_db": 10, "harmonic": 2}
    with pytest.raises(ScenarioError, match="harmonic"):
        tp.TransmitterPattern(scenario_from_dict(d, path))


# --- the link -------------------------------------------------------------------------------------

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
    lat, lon, _ = geometry.enu_to_geodetic(east_m, north_m, 0.0, ORIGIN)
    return GeoPoint(float(lat), float(lon), ground_m + agl_m)


PLATFORMS = [(30.0, 40.0, 20.0), (-180.0, 90.0, 60.0), (350.0, -200.0, 100.0), (900.0, 600.0, 120.0),
             (0.0, 0.0, 50.0), (-1500.0, -1300.0, 80.0), (5.0, -3.0, 120.0)]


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


def test_absent_or_disabled_is_bit_for_bit(tmp_path):
    """With the section absent or disabled, faded_power is received_power's result exactly, with
    pattern_db = 0.0, and turning the pattern on changes received_power not at all. (The report
    also compares 600 results from before and after this task, bit for bit.)"""
    the_site = flat_site(tmp_path)
    absent = link.Link(scenario(None, the_site=the_site))
    tx = absent.scenario.transmitters[0]
    others = [link.Link(scenario(s, the_site=the_site), dem=absent.dem)
              for s in ({"enabled": False}, {"enabled": False, "peak_to_peak_db": 10.0}, on())]
    for e, n, agl in PLATFORMS:
        p = platform_at(e, n, agl)
        median = absent.received_power(tx, p, LEVEL)
        faded = absent.faded_power(tx, p, LEVEL)
        assert _same(median, faded) and faded.pattern_db == 0.0
        assert faded.faded_power_dbm == faded.received_power_dbm
        for lk in others[:2]:
            assert _same(lk.faded_power(tx, p, LEVEL), median)
        assert _same(others[2].received_power(tx, p, LEVEL), median)


def test_faded_power_fills_pattern_db(tmp_path):
    the_site = flat_site(tmp_path)
    sc = scenario(on(), seed=21, ids=("a", "b"), blocks={"b": {"enabled": False}}, the_site=the_site, drop_m=4.6)
    lk = link.Link(sc)
    pat = tp.TransmitterPattern(sc)
    a, b = sc.transmitters
    for e, n, agl in PLATFORMS:
        p = platform_at(e, n, agl)
        r = lk.faded_power(a, p, LEVEL)
        assert _same(dataclasses.replace(r, pattern_db=0.0), lk.received_power(a, p, LEVEL))
        want = float(pat.pattern_db("a", (r.azimuth_rx_to_tx_deg + 180.0) % 360.0, -r.elevation_at_rx_deg))
        assert r.pattern_db == want
        assert r.faded_power_dbm == r.received_power_dbm - r.shadowing_db - r.fading_db - r.pattern_db
        assert lk.faded_power(b, p, LEVEL).pattern_db == 0.0
    # Straight above the transmitter the term is 0 (here 1e-19 dB: the platform is 1e-10 m off the
    # vertical after the round trip through latitude and longitude); off to the side it is not.
    assert abs(lk.faded_power(a, platform_at(0.0, 0.0, 50.0), LEVEL).pattern_db) < 1e-12
    assert lk.faded_power(a, platform_at(-180.0, 90.0, 60.0), LEVEL).pattern_db != 0.0


def test_link_direction_against_the_transmitters_own_frame(tmp_path):
    """faded_power turns the receiver's line of sight around, which treats the two local verticals
    as parallel. Seen from the transmitter's own frame the elevation differs by about the angle
    between the verticals, d / R (0.0045 degrees at 500 m), and the azimuth by the convergence of
    the meridians, the change in longitude times sin(lat), which is at most d tan(lat) / R
    (0.0063 degrees at 500 m and 54.4 degrees north). Each is checked against its bound with 10%
    for the ellipsoid's radii."""
    the_site = flat_site(tmp_path)
    sc = scenario(on(), the_site=the_site, drop_m=4.6)
    lk = link.Link(sc)
    tx = sc.transmitters[0]
    for e, n, agl in PLATFORMS:
        p = platform_at(e, n, agl)
        r = lk.faded_power(tx, p, LEVEL)
        tx_point = GeoPoint(tx.position.lat_deg, tx.position.lon_deg, r.tx_ground_amsl_m + tx.height_agl_m)
        rx_point = GeoPoint(p.lat_deg, p.lon_deg, p.amsl_m - 4.6)  # the receiving antenna
        az, el, _ = (float(v) for v in geometry.look_angles(tx_point, rx_point))
        bound_deg = math.degrees(r.ground_distance_m / EARTH_RADIUS_M) * 1.1 + 1e-9
        assert abs(el - (-r.elevation_at_rx_deg)) <= bound_deg
        if r.ground_distance_m > 1.0:
            daz = (az - (r.azimuth_rx_to_tx_deg + 180.0) + 180.0) % 360.0 - 180.0
            assert abs(daz) <= bound_deg * math.tan(math.radians(LAT0))
