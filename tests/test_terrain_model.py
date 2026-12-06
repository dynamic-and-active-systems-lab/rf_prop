"""Tests for the ITU-R P.1812 wrapper in uavrt_sim.models.terrain_model.

The reference tests run the ITU's own validation examples for P.1812-8 (tests/data/terrain_model,
see SOURCE.md there) through the wrapper and compare with the ITU's published basic transmission
losses at the tolerance of the ITU's validation script, 1e-6 dB.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from uavrt_sim.models import terrain_model as tm
from uavrt_sim.models.types import TerrainProfile

DATA_DIR = Path(__file__).parent / "data" / "terrain_model" / "itu_p1812_8"
PROFILE_DIR = DATA_DIR / "validation_profiles"
RESULTS_DIR = DATA_DIR / "validation_results"

# validate_p1812.m in the ITU's P_1812_8.zip: "tol = 1e-6" (dB, on field strength, which differs
# from basic transmission loss by a constant, P.1812-8 Annex 1 equation (70)).
ITU_TOLERANCE_DB = 1e-6

FREQ_HZ = 150e6


# --- Reading the ITU validation files --------------------------------------------------------


def _fields(line: str) -> list[str]:
    fields = [f.strip() for f in line.rstrip("\n").split(",")]
    while fields and fields[-1] == "":
        fields.pop()
    return fields


def read_itu_profile(path: Path) -> dict:
    """Parse one ITU-R SG3 validation profile ("Fryderyk_csv" format) into plain values."""
    header: dict[str, str] = {}
    profile_rows: list[list[str]] = []
    measurement_rows: list[list[str]] = []
    section = None
    for line in path.read_text().splitlines():
        fields = _fields(line)
        if not fields:
            continue
        if fields[0] in ("{Begin of Profile}", "{Begin of Measurements}"):
            section = fields[0]
            continue
        if fields[0] in ("{End of Profile}", "{End of Measurements}"):
            section = None
            continue
        if section == "{Begin of Profile}":
            if not fields[0].startswith("Number of Points"):
                profile_rows.append(fields)
        elif section == "{Begin of Measurements}":
            measurement_rows.append(fields)
        elif len(fields) >= 2 and fields[0].endswith(":"):
            header[fields[0]] = fields[1]

    assert header["First Point TX or RX:"] == "T"
    profile = np.array([[float(x) for x in row[:5]] for row in profile_rows])
    measurements = []
    for row in measurement_rows:
        # Columns: frequency MHz, Tx height, Tx effective height, Rx height, polarization
        # (1 H, 2 V), ..., time percentage (index 14), ..., basic transmission loss (index 17).
        measurements.append(
            dict(
                f_mhz=float(row[0]),
                htx_m=float(row[1]),
                hrx_m=float(row[3]),
                pol=int(row[4]),
                time_pct=float(row[14]),
                lb_db=float(row[17]),
            )
        )
    return dict(
        tx_lat=float(header["Tx LAT:"]),
        tx_lon=float(header["Tx LON:"]),
        rx_lat=float(header["Rx LAT:"]),
        rx_lon=float(header["Rx LON:"]),
        dn=float(header["Average annual values dN (N-units/km):"]),
        n0=float(header["Average annual sea-level surface refractivity No (N-units):"]),
        d_km=profile[:, 0],
        h_m=profile[:, 1],
        r_m=profile[:, 3],
        zone=profile[:, 4].astype(int),
        measurements=measurements,
    )


def read_itu_result_lb(path: Path) -> float:
    for line in path.read_text().splitlines():
        fields = _fields(line)
        if fields and fields[0] == "Lb (dB)":
            return float(fields[3])
    raise AssertionError(f"no Lb line in {path}")


def _validation_cases() -> list:
    cases = []
    for path in sorted(PROFILE_DIR.glob("*.csv")):
        parsed = read_itu_profile(path)
        for k in range(len(parsed["measurements"])):
            cases.append(pytest.param(path.name, k, id=f"{path.stem}-{k + 1}"))
    return cases


VALIDATION_CASES = _validation_cases()


def profile_from_itu(parsed: dict) -> TerrainProfile:
    """The ITU profile as a TerrainProfile, in meters. Only the end positions matter to P.1812;
    intermediate positions are interpolated linearly between them."""
    d_m = parsed["d_km"] * 1000.0
    frac = parsed["d_km"] / parsed["d_km"][-1]
    return TerrainProfile(
        distance_m=d_m,
        ground_amsl_m=parsed["h_m"].copy(),
        lat_deg=parsed["tx_lat"] + frac * (parsed["rx_lat"] - parsed["tx_lat"]),
        lon_deg=parsed["tx_lon"] + frac * (parsed["rx_lon"] - parsed["tx_lon"]),
        clutter_height_m=parsed["r_m"].copy(),
    )


# --- Helpers for synthetic paths ---------------------------------------------------------------


def flat_profile(length_m: float, n: int = None, ground_m: float = 100.0, **kwargs) -> TerrainProfile:
    if n is None:
        n = max(5, int(length_m // 30) + 1)
    d = np.linspace(0.0, length_m, n)
    return TerrainProfile(
        distance_m=d,
        ground_amsl_m=np.full(n, ground_m),
        lat_deg=-36.87 + d / 111_000.0,
        lon_deg=np.full(n, 175.19),
        **kwargs,
    )


def hilly_profile(length_m: float = 3000.0, **kwargs) -> TerrainProfile:
    """A path with a ridge between tag and drone, so diffraction dominates."""
    n = int(length_m // 30) + 1
    d = np.linspace(0.0, length_m, n)
    ground = 50.0 + 40.0 * np.exp(-(((d - 0.4 * length_m) / 200.0) ** 2))
    return TerrainProfile(
        distance_m=d,
        ground_amsl_m=ground,
        lat_deg=54.43 + d / 111_000.0,
        lon_deg=np.full(n, -2.96),
        **kwargs,
    )


def free_space_loss_db(distance_m: float, frequency_hz: float) -> float:
    # ITU-R P.525-4, equation (4): Lbf = 32.4 + 20 log f + 20 log d, f in MHz, d in km.
    return 32.4 + 20 * math.log10(frequency_hz / 1e6) + 20 * math.log10(distance_m / 1000.0)


# --- Reference tests ---------------------------------------------------------------------------


@pytest.mark.reference
def test_all_itu_validation_examples_found():
    # P_1812_8.zip has 19 profiles with 63 measurement rows, one results file each.
    assert len(VALIDATION_CASES) == 63
    assert len(list(RESULTS_DIR.glob("*_[0-9].csv"))) == 63


@pytest.mark.reference
@pytest.mark.parametrize("profile_name,k", VALIDATION_CASES)
def test_itu_validation_example(profile_name, k):
    """The ITU's validation example, converted to meters, through the wrapper's conversion and
    call, matches the ITU's published basic transmission loss."""
    parsed = read_itu_profile(PROFILE_DIR / profile_name)
    m = parsed["measurements"][k]
    expected_db = m["lb_db"]
    # The two ITU sources for the expected value (profile file, results log) agree.
    result_file = RESULTS_DIR / f"{Path(profile_name).stem}_{k + 1}.csv"
    assert read_itu_result_lb(result_file) == pytest.approx(expected_db, abs=1e-6)

    profile = profile_from_itu(parsed)
    polarization = {1: "horizontal", 2: "vertical"}[m["pol"]]
    inputs, _ = tm.p1812_inputs(
        profile, m["f_mhz"] * 1e6, m["htx_m"], m["hrx_m"], polarization, 50.0, m["time_pct"]
    )
    # The wrapper's unit conversion recovers the file's own kilometers, heights and clutter.
    np.testing.assert_allclose(inputs.d, parsed["d_km"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(inputs.h, parsed["h_m"])
    np.testing.assert_array_equal(inputs.R, parsed["r_m"])
    assert inputs.f == pytest.approx(m["f_mhz"] / 1e3, rel=1e-15)
    assert (inputs.phi_t, inputs.lam_t) == (parsed["tx_lat"], parsed["tx_lon"])
    assert (inputs.phi_r, inputs.lam_r) == pytest.approx((parsed["rx_lat"], parsed["rx_lon"]), abs=1e-12)

    # The examples carry their own refractivity and radio-climatic zones, which the simulator's
    # wrapper fixes (refractivity) or does not know (zones); dct and dcr as in validate_p1812.m.
    zone = tuple(int(z) for z in parsed["zone"])
    inputs = dataclasses.replace(
        inputs,
        zone=zone,
        DN=parsed["dn"],
        N0=parsed["n0"],
        dct=0.0 if zone[0] == 1 else 500.0,
        dcr=0.0 if zone[-1] == 1 else 500.0,
    )
    result = tm.run_p1812(inputs)
    assert result.basic_loss_db == pytest.approx(expected_db, abs=ITU_TOLERANCE_DB)


# --- Unit conversion -------------------------------------------------------------------------


def test_meters_profile_matches_reference_called_in_km():
    """A profile in meters through terrain_loss gives the loss Py1812 gives when called directly
    with the ITU file's kilometers."""
    parsed = read_itu_profile(PROFILE_DIR / "b2iseac_rural_land_10km.csv")
    profile = profile_from_itu(parsed)
    result = tm.terrain_loss(profile, 95.3e6, 60.0, 10.0, "horizontal", 50.0, 50.0)

    p1812 = tm._p1812_module()
    n = len(parsed["d_km"])
    direct_db, _ = p1812.bt_loss(
        0.0953, 50.0, parsed["d_km"], parsed["h_m"], parsed["r_m"], np.full(n, 4), 60.0, 10.0, 1,
        parsed["tx_lat"], parsed["rx_lat"], parsed["tx_lon"], parsed["rx_lon"],
        DN=tm.REFERENCE_DN, N0=tm.REFERENCE_N0,
    )
    assert result.basic_loss_db == pytest.approx(float(direct_db), abs=1e-9)


def test_notes_reproduce_the_loss_against_the_reference():
    """notes["inputs"] holds exactly what was passed: calling Py1812 with it gives the same loss."""
    result = tm.terrain_loss(hilly_profile(clutter_class=["forest"] * 101), FREQ_HZ, 1.0, 60.0, "vertical")
    i = result.notes["inputs"]
    p1812 = tm._p1812_module()
    direct_db, _ = p1812.bt_loss(
        i["f"], i["p"], np.array(i["d"]), np.array(i["h"]), np.array(i["R"]), np.array(i["zone"]),
        i["htg"], i["hrg"], i["pol"], i["phi_t"], i["phi_r"], i["lam_t"], i["lam_r"],
        pL=i["pL"], sigmaL=i["sigmaL"], DN=i["DN"], N0=i["N0"], dct=i["dct"], dcr=i["dcr"],
        flag4=i["flag4"],
    )
    assert result.basic_loss_db == float(direct_db)
    assert result.notes["reference_log"]["Lb (dB)"] == pytest.approx(result.basic_loss_db, abs=1e-6)
    assert i["f"] == FREQ_HZ / 1e9 and i["d"][-1] == 3.0


# --- Validity flag -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "length_m,valid",
    [(249.0, False), (250.0, True), (251.0, True), (3_000_000.0, True), (3_000_100.0, False)],
)
def test_validity_flag_on_distance(length_m, valid):
    result = tm.terrain_loss(flat_profile(length_m, n=11), FREQ_HZ, 1.0, 50.0, "vertical")
    assert result.in_validity_range is valid
    assert np.isfinite(result.basic_loss_db)
    assert bool(result.notes["validity_problems"]) is not valid


@pytest.mark.parametrize(
    "frequency_hz,valid", [(29.9e6, False), (30e6, True), (6e9, True), (6.01e9, False)]
)
def test_validity_flag_on_frequency(frequency_hz, valid):
    result = tm.terrain_loss(flat_profile(1000.0), frequency_hz, 2.0, 50.0, "vertical")
    assert result.in_validity_range is valid
    assert np.isfinite(result.basic_loss_db)
    # Py1812 prints a warning outside 30 MHz to 6 GHz; it lands in notes, not on stdout.
    assert bool(result.notes["reference_messages"]) is not valid


@pytest.mark.parametrize("which", ["tx_height_agl_m", "rx_height_agl_m"])
@pytest.mark.parametrize("height_m", [1.0, 1.001, 2999.0, 3000.0])
def test_heights_just_inside_limits_are_valid(which, height_m):
    heights = {"tx_height_agl_m": 10.0, "rx_height_agl_m": 10.0, which: height_m}
    result = tm.terrain_loss(flat_profile(1000.0), FREQ_HZ, polarization="vertical", **heights)
    assert result.in_validity_range


@pytest.mark.parametrize("which", ["tx_height_agl_m", "rx_height_agl_m"])
@pytest.mark.parametrize("height_m", [0.05, 0.5, 0.999, 3000.5])
def test_heights_just_outside_limits_raise(which, height_m):
    """The reference refuses antenna heights outside 1 to 3000 m (open question 1 in
    docs/INTERFACES.md section 9); the wrapper raises ValueError naming the argument."""
    heights = {"tx_height_agl_m": 10.0, "rx_height_agl_m": 10.0, which: height_m}
    with pytest.raises(ValueError, match=which):
        tm.terrain_loss(flat_profile(1000.0), FREQ_HZ, polarization="vertical", **heights)


@pytest.mark.parametrize("location_pct,valid", [(0.5, False), (1.0, True), (99.0, True), (99.5, False)])
def test_validity_flag_on_location_pct(location_pct, valid):
    result = tm.terrain_loss(flat_profile(1000.0), FREQ_HZ, 1.0, 50.0, "vertical", location_pct)
    assert result.in_validity_range is valid


@pytest.mark.parametrize("time_pct", [0.5, 50.5])
def test_time_pct_outside_limits_raises(time_pct):
    with pytest.raises(ValueError, match="time_pct"):
        tm.terrain_loss(flat_profile(1000.0), FREQ_HZ, 1.0, 50.0, "vertical", 50.0, time_pct)


def test_validity_flag_on_latitude():
    profile = flat_profile(1000.0)
    profile.lat_deg = profile.lat_deg - 45.0  # tag near -81.87 degrees
    result = tm.terrain_loss(profile, FREQ_HZ, 1.0, 50.0, "vertical")
    assert not result.in_validity_range


# --- What the reference does with a low tag and a short path -------------------------------


@pytest.mark.parametrize("tag_height_m", [0.05, 0.5])
def test_reference_refuses_tag_below_one_meter(tag_height_m):
    """Finding for open question 1: Py1812 itself raises at 0.05 m and 0.5 m; it neither clamps nor
    returns a number. (The ITU's MATLAB reference does the same, in check_limit.m.)"""
    p1812 = tm._p1812_module()
    d_km = np.linspace(0.0, 1.0, 11)
    with pytest.raises(ValueError, match="Tx antenna height"):
        p1812.bt_loss(
            0.15, 50.0, d_km, np.full(11, 100.0), np.zeros(11), np.full(11, 4), tag_height_m, 50.0,
            2, -36.87, -36.86, 175.19, 175.19, DN=tm.REFERENCE_DN, N0=tm.REFERENCE_N0,
        )


@pytest.mark.parametrize("length_m", [20.0, 50.0, 100.0, 150.0])
def test_short_clear_path_returns_free_space_loss(length_m):
    """Finding for paths under P.1812's 250 m minimum: the reference has no minimum distance and,
    on a clear path, returns free-space loss over the slant range (ITU-R P.525-4 equation (4))
    with no ground reflection. The result is flagged out of range."""
    profile = flat_profile(length_m, n=5)
    result = tm.terrain_loss(profile, FREQ_HZ, 1.0, 100.0, "vertical")
    slant_m = math.hypot(length_m, 100.0 - 1.0)
    assert not result.in_validity_range
    assert result.basic_loss_db == pytest.approx(free_space_loss_db(slant_m, FREQ_HZ), abs=0.01)


def test_profile_with_fewer_than_five_points_raises():
    """Py1812 needs at least 5 points (P.1812-8 itself asks for 3)."""
    tm.terrain_loss(flat_profile(1000.0, n=5), FREQ_HZ, 1.0, 50.0, "vertical")
    with pytest.raises(ValueError, match="profile has 4 points"):
        tm.terrain_loss(flat_profile(1000.0, n=4), FREQ_HZ, 1.0, 50.0, "vertical")


# --- Sanity ------------------------------------------------------------------------------------


@pytest.mark.parametrize("drone_height_m", [30.0, 120.0])
def test_flat_profile_loss_increases_with_distance(drone_height_m):
    lengths_m = [300.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 20000.0]
    losses = [
        tm.terrain_loss(flat_profile(L), FREQ_HZ, 1.0, drone_height_m, "vertical").basic_loss_db
        for L in lengths_m
    ]
    assert np.all(np.diff(losses) > 0), losses


def test_result_fields():
    result = tm.terrain_loss(hilly_profile(), FREQ_HZ, 1.0, 60.0, "vertical")
    assert isinstance(result.basic_loss_db, float)
    assert result.model == "p1812"
    assert result.notes["implementation"].startswith("Py1812 8.")
    assert result.notes["refractivity_source"].startswith("ITU-R P.453-14")
    # A ridge 40 m high between a 1 m tag and a 60 m drone costs well over free space.
    assert result.basic_loss_db > result.notes["reference_log"]["Lbfs"] + 10.0


def test_polarization_is_passed_through():
    h = tm.terrain_loss(hilly_profile(), FREQ_HZ, 1.0, 60.0, "horizontal")
    v = tm.terrain_loss(hilly_profile(), FREQ_HZ, 1.0, 60.0, "vertical")
    assert (h.notes["inputs"]["pol"], v.notes["inputs"]["pol"]) == (1, 2)


def test_itm_not_implemented():
    with pytest.raises(NotImplementedError, match="ITM"):
        tm.terrain_loss(flat_profile(1000.0), FREQ_HZ, 1.0, 50.0, "vertical", model="itm")


def test_impossible_inputs_raise():
    with pytest.raises(ValueError, match="tx_height_agl_m"):
        tm.terrain_loss(flat_profile(1000.0), FREQ_HZ, -0.1, 50.0, "vertical")
    with pytest.raises(ValueError, match="frequency_hz"):
        tm.terrain_loss(flat_profile(1000.0), 0.0, 1.0, 50.0, "vertical")
    with pytest.raises(ValueError, match="location_pct"):
        tm.terrain_loss(flat_profile(1000.0), FREQ_HZ, 1.0, 50.0, "vertical", 100.0)
    with pytest.raises(ValueError, match="polarization"):
        tm.terrain_loss(flat_profile(1000.0), FREQ_HZ, 1.0, 50.0, "circular")


# --- Clutter -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "clutter_class,expected_m",
    [("open", 0.0), ("grass", 0.0), ("scrub", 0.0), ("forest", 15.0), ("suburban", 10.0),
     ("urban", 15.0), ("water", 0.0)],
)
def test_clutter_class_defaults_follow_p1812_table_2(clutter_class, expected_m):
    profile = flat_profile(1000.0, n=11, clutter_class=[clutter_class] * 11)
    result = tm.terrain_loss(profile, FREQ_HZ, 1.0, 50.0, "vertical")
    assert result.notes["inputs"]["R"] == (expected_m,) * 11


def test_clutter_height_from_profile_overrides_class_default():
    heights = np.full(11, 22.0)
    heights[3] = np.nan  # no height here: the class default applies
    profile = flat_profile(1000.0, n=11, clutter_class=["forest"] * 11, clutter_height_m=heights)
    r = tm.terrain_loss(profile, FREQ_HZ, 1.0, 50.0, "vertical").notes["inputs"]["R"]
    assert r[3] == 15.0 and all(x == 22.0 for i, x in enumerate(r) if i != 3)


def test_clutter_raises_loss_but_not_at_the_end_points():
    """P.1812-8 equation (1d) adds clutter at intermediate points only: forest along the path
    raises the loss, forest at the tag and drone points alone does not change it."""
    n = 101
    bare = tm.terrain_loss(flat_profile(3000.0, n=n), FREQ_HZ, 1.0, 30.0, "vertical").basic_loss_db
    along = np.full(n, 15.0)
    ends = np.zeros(n)
    ends[[0, -1]] = 15.0
    forest = tm.terrain_loss(
        flat_profile(3000.0, n=n, clutter_height_m=along), FREQ_HZ, 1.0, 30.0, "vertical"
    ).basic_loss_db
    ends_only = tm.terrain_loss(
        flat_profile(3000.0, n=n, clutter_height_m=ends), FREQ_HZ, 1.0, 30.0, "vertical"
    ).basic_loss_db
    assert forest > bare + 5.0
    assert ends_only == bare


def test_unknown_clutter_class_raises():
    with pytest.raises(ValueError, match="clutter_class"):
        tm.terrain_loss(flat_profile(1000.0, n=5, clutter_class=["jungle"] * 5), FREQ_HZ, 1.0, 50.0, "vertical")


# --- Location percentage, refractivity, zones --------------------------------------------------


def test_location_pct_50_adds_no_variability():
    result = tm.terrain_loss(hilly_profile(), FREQ_HZ, 1.0, 5.0, "vertical", 50.0)
    assert result.notes["inputs"]["sigmaL"] == 0.0


def test_location_pct_applies_p1812_equations_64_and_65():
    """At 90% of locations the loss rises by I(0.1) sigma_L (P.1812-8 equation (69)), with sigma_L
    from equation (64) at w_a = 100 m, times u(h) = 1 for a receiver below the clutter (eq (65))."""
    profile = hilly_profile(clutter_height_m=np.full(101, 15.0))
    median = tm.terrain_loss(profile, FREQ_HZ, 1.0, 5.0, "vertical", 50.0)
    p90 = tm.terrain_loss(profile, FREQ_HZ, 1.0, 5.0, "vertical", 90.0)
    sigma_l_db = (0.024 * 0.15 + 0.52) * 100.0**0.28
    assert p90.notes["inputs"]["sigmaL"] == pytest.approx(sigma_l_db, rel=1e-12)
    # I(0.1) = 1.28155 (inverse complementary normal); Attachment 2's approximation is within 4.5e-4.
    assert p90.basic_loss_db - median.basic_loss_db == pytest.approx(1.28155 * sigma_l_db, abs=1e-3)
    # A receiver 10 m or more above the clutter has no location variability (u(h) = 0).
    high = tm.terrain_loss(profile, FREQ_HZ, 1.0, 25.0, "vertical", 90.0)
    assert high.notes["inputs"]["sigmaL"] == 0.0


def test_reference_refractivity_is_p453_reference_atmosphere():
    # ITU-R P.453-14 equation (11) with N0 = 315 and h0 = 7.35 km, over the lowest kilometer.
    assert tm.REFERENCE_DN == pytest.approx(315.0 * (1 - math.exp(-1 / 7.35)), rel=1e-12)
    assert tm.REFERENCE_DN == pytest.approx(40.07, abs=0.01)


def test_radio_climatic_zone_does_not_matter_at_median_time():
    """Treating every point as inland: at time_pct = 50, coastal land with the coast 1 km away gives
    the same loss on a short hilly path, so the zone the profile cannot supply does not matter."""
    profile = hilly_profile()
    inputs, _ = tm.p1812_inputs(profile, FREQ_HZ, 1.0, 60.0, "vertical")
    inland = tm.run_p1812(inputs).basic_loss_db
    coastal = tm.run_p1812(
        dataclasses.replace(inputs, zone=(3,) * len(inputs.d), dct=1.0, dcr=1.0)
    ).basic_loss_db
    assert coastal == pytest.approx(inland, abs=1e-9)


# --- Site refractivity (task w1-3b) ------------------------------------------------------------

# Median refractivity at Ponui from the ITU-R P.1812 maps, as in sites/ponui/site.yaml.
PONUI_DN = 43.3
PONUI_N0 = 333.7

# Losses from terrain_loss before the refractivity arguments existed (commit 8222e1e on main,
# computed 2026-12-06 with Py1812 8.0 at commit 6c9061d). Calls without refractivity must still
# give these.
LOSSES_BEFORE_W1_3B = [
    (dict(profile="hilly", f=150e6, htx=1.0, hrx=60.0, pol="vertical"), 108.39849795333271),
    (dict(profile="hilly_forest", f=150e6, htx=1.0, hrx=30.0, pol="horizontal"), 123.74953762564273),
    (dict(profile="flat", f=150e6, htx=1.0, hrx=50.0, pol="vertical"), 84.42276104395901),
    (dict(profile="hilly", f=433e6, htx=2.0, hrx=5.0, pol="vertical", time_pct=1.0), 123.57332797609688),
]


def _regression_call(case: dict, **refractivity) -> tm.TerrainLossResult:
    profile = {
        "hilly": hilly_profile,
        "hilly_forest": lambda: hilly_profile(clutter_class=["forest"] * 101),
        "flat": lambda: flat_profile(1000.0),
    }[case["profile"]]()
    return tm.terrain_loss(
        profile, case["f"], case["htx"], case["hrx"], case["pol"], 50.0, case.get("time_pct", 50.0),
        **refractivity,
    )


@pytest.mark.parametrize("case,expected_db", LOSSES_BEFORE_W1_3B)
def test_no_refractivity_given_leaves_results_unchanged(case, expected_db):
    """Without refractivity, and with both arguments None, the loss is what it was before them."""
    default = _regression_call(case)
    explicit_none = _regression_call(
        case, refractivity_lapse_n_units_per_km=None, sea_level_refractivity_n_units=None
    )
    assert default.basic_loss_db == pytest.approx(expected_db, abs=1e-9)
    assert explicit_none.basic_loss_db == default.basic_loss_db
    assert (default.notes["inputs"]["DN"], default.notes["inputs"]["N0"]) == (tm.REFERENCE_DN, tm.REFERENCE_N0)
    assert default.notes["refractivity_source"].startswith("ITU-R P.453-14")


def _spy_on_bt_loss(monkeypatch) -> list[dict]:
    """Record the keyword arguments of every call to Py1812's bt_loss."""
    p1812 = tm._p1812_module()
    real = p1812.bt_loss
    calls: list[dict] = []

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(p1812, "bt_loss", spy)
    return calls


def test_ponui_refractivity_reaches_py1812_and_notes(monkeypatch):
    calls = _spy_on_bt_loss(monkeypatch)
    result = tm.terrain_loss(
        hilly_profile(), FREQ_HZ, 1.0, 60.0, "vertical",
        refractivity_lapse_n_units_per_km=PONUI_DN, sea_level_refractivity_n_units=PONUI_N0,
    )
    assert len(calls) == 1
    assert calls[0]["DN"] == PONUI_DN and calls[0]["N0"] == PONUI_N0
    assert (result.notes["inputs"]["DN"], result.notes["inputs"]["N0"]) == (PONUI_DN, PONUI_N0)
    assert result.notes["refractivity"] == {
        "refractivity_lapse_n_units_per_km": PONUI_DN,
        "refractivity_lapse_source": "given by caller",
        "sea_level_refractivity_n_units": PONUI_N0,
        "sea_level_refractivity_source": "given by caller",
    }
    assert result.notes["refractivity_source"] == "given by caller"
    # Py1812's own log records the values it used.
    assert result.notes["reference_log"]["DN"] == pytest.approx(PONUI_DN, abs=1e-6)
    assert result.notes["reference_log"]["N0"] == pytest.approx(PONUI_N0, abs=1e-6)


@pytest.mark.parametrize("given", ["refractivity_lapse_n_units_per_km", "sea_level_refractivity_n_units"])
def test_one_refractivity_value_given_keeps_reference_for_the_other(monkeypatch, given):
    calls = _spy_on_bt_loss(monkeypatch)
    value = {"refractivity_lapse_n_units_per_km": PONUI_DN, "sea_level_refractivity_n_units": PONUI_N0}[given]
    result = tm.terrain_loss(hilly_profile(), FREQ_HZ, 1.0, 60.0, "vertical", **{given: value})
    if given == "refractivity_lapse_n_units_per_km":
        assert (calls[0]["DN"], calls[0]["N0"]) == (PONUI_DN, tm.REFERENCE_N0)
        assert result.notes["refractivity"]["refractivity_lapse_source"] == "given by caller"
        assert result.notes["refractivity"]["sea_level_refractivity_source"].startswith("ITU-R P.453-14")
        assert result.notes["refractivity_source"].startswith("dN given by caller; N0 ITU-R P.453-14")
    else:
        assert (calls[0]["DN"], calls[0]["N0"]) == (tm.REFERENCE_DN, PONUI_N0)
        assert result.notes["refractivity"]["refractivity_lapse_source"].startswith("ITU-R P.453-14")
        assert result.notes["refractivity"]["sea_level_refractivity_source"] == "given by caller"
        assert result.notes["refractivity_source"].startswith("dN ITU-R P.453-14")


def test_refractivity_is_used_by_the_reference():
    """The given values are used, not just recorded. dN sets the median effective Earth radius,
    ae = 6371 * 157 / (157 - dN) km (P.1812-8 equations (6) and (7a)), and N0 enters only the
    troposcatter loss Lbs, which falls as N0 rises (P.1812-8 Annex 1 section 4.4)."""
    reference = tm.terrain_loss(hilly_profile(), FREQ_HZ, 1.0, 5.0, "vertical")
    ponui = tm.terrain_loss(
        hilly_profile(), FREQ_HZ, 1.0, 5.0, "vertical",
        refractivity_lapse_n_units_per_km=PONUI_DN, sea_level_refractivity_n_units=PONUI_N0,
    )
    for result, dn in ((reference, tm.REFERENCE_DN), (ponui, PONUI_DN)):
        # Py1812's log keeps 10 significant figures.
        assert result.notes["reference_log"]["ae (km)"] == pytest.approx(6371 * 157 / (157 - dn), rel=1e-9)
    assert ponui.notes["reference_log"]["Lbs (dB)"] < reference.notes["reference_log"]["Lbs (dB)"] - 2.0
    assert ponui.basic_loss_db != reference.basic_loss_db


INLAND_VALIDATION_CASES = [
    c for c in VALIDATION_CASES
    if set(read_itu_profile(PROFILE_DIR / c.values[0])["zone"].tolist()) == {tm.INLAND_ZONE}
]


@pytest.mark.reference
def test_inland_validation_examples_counted():
    # 15 of the 19 ITU profiles (51 of the 63 rows) are inland only.
    assert len(INLAND_VALIDATION_CASES) == 51


@pytest.mark.reference
@pytest.mark.parametrize("profile_name,k", INLAND_VALIDATION_CASES)
def test_inland_itu_validation_example_through_terrain_loss(profile_name, k):
    """The ITU's inland-only examples need nothing but their own refractivity beyond what
    terrain_loss already does, so they run through terrain_loss itself, unaltered, and match the
    ITU's published basic transmission loss."""
    parsed = read_itu_profile(PROFILE_DIR / profile_name)
    m = parsed["measurements"][k]
    polarization = {1: "horizontal", 2: "vertical"}[m["pol"]]
    result = tm.terrain_loss(
        profile_from_itu(parsed), m["f_mhz"] * 1e6, m["htx_m"], m["hrx_m"], polarization, 50.0,
        m["time_pct"],
        refractivity_lapse_n_units_per_km=parsed["dn"], sea_level_refractivity_n_units=parsed["n0"],
    )
    assert (result.notes["inputs"]["DN"], result.notes["inputs"]["N0"]) == (parsed["dn"], parsed["n0"])
    assert result.basic_loss_db == pytest.approx(m["lb_db"], abs=ITU_TOLERANCE_DB)


@pytest.mark.parametrize(
    "name,value",
    [
        ("refractivity_lapse_n_units_per_km", 24.5),
        ("refractivity_lapse_n_units_per_km", 79.9),
        ("sea_level_refractivity_n_units", 294.2),
        ("sea_level_refractivity_n_units", 389.2),
        # Flagstaff, from the w1-3 report: the lowest of the three sites' dN.
        ("refractivity_lapse_n_units_per_km", 29.7),
    ],
)
def test_refractivity_at_the_map_limits_is_accepted(name, value):
    result = tm.terrain_loss(hilly_profile(), FREQ_HZ, 1.0, 60.0, "vertical", **{name: value})
    assert np.isfinite(result.basic_loss_db)
    assert value in (result.notes["inputs"]["DN"], result.notes["inputs"]["N0"])


@pytest.mark.parametrize(
    "name,value",
    [
        ("refractivity_lapse_n_units_per_km", 24.4),
        ("refractivity_lapse_n_units_per_km", 80.0),
        ("refractivity_lapse_n_units_per_km", -40.1),  # sign error: dN is positive in P.1812
        ("refractivity_lapse_n_units_per_km", 333.7),  # N0 passed as dN
        ("refractivity_lapse_n_units_per_km", math.nan),
        ("sea_level_refractivity_n_units", 294.1),
        ("sea_level_refractivity_n_units", 389.3),
        ("sea_level_refractivity_n_units", 43.3),  # dN passed as N0
        ("sea_level_refractivity_n_units", math.inf),
        ("sea_level_refractivity_n_units", "333.7"),
    ],
)
def test_refractivity_outside_the_maps_raises(name, value):
    """The ITU maps hold dN 24.579 to 79.898 N-units/km and N0 294.251 to 389.136 N-units
    (P.1812-8 Annex 1 section 3.5, files DN50.txt and N050.txt); the wrapper accepts those
    rounded outward to 0.1 and raises ValueError naming the argument otherwise."""
    with pytest.raises(ValueError, match=name):
        tm.terrain_loss(hilly_profile(), FREQ_HZ, 1.0, 60.0, "vertical", **{name: value})
    with pytest.raises(ValueError, match=name):
        tm.p1812_inputs(hilly_profile(), FREQ_HZ, 1.0, 60.0, "vertical", **{name: value})


def test_map_limits_contain_the_ponui_and_cumbria_site_files():
    """The site files' values (sites/*/site.yaml) are inside the accepted range."""
    from uavrt_sim.models import scenario

    sites_dir = Path(__file__).parent.parent / "sites"
    for name in ("ponui", "cumbria-ambleside"):
        site = scenario.load_site(sites_dir / name / "site.yaml")
        assert site.refractivity_lapse_n_units_per_km is not None
        tm.p1812_inputs(
            hilly_profile(), FREQ_HZ, 1.0, 60.0, "vertical",
            refractivity_lapse_n_units_per_km=site.refractivity_lapse_n_units_per_km,
            sea_level_refractivity_n_units=site.sea_level_refractivity_n_units,
        )
