"""The parameter list (rf_prop/parameters.py) against the loaders it describes. Task rp3-2.

The loaders have no function that lists the keys they accept, but they reject an unknown key with a
message that ends "allowed: [...]". So the accepted keys are read from the loaders themselves: an
unknown key is planted in every mapping of a pair of files that use every section, and each message
gives that mapping's full list. A key added to a loader shows up here without anyone editing this
file. Defaults and limits are checked by loading files, not by comparing constants.
"""

import ast
import copy
import json
import math
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from rf_prop import cli, cover, link, parameters, terrain_model, tworay
from rf_prop.fading import read_settings
from rf_prop.parameters import PARAMETERS, SECTIONS, parameter
from rf_prop.scenario import ScenarioError, elevation_order, load_scenario
from rf_prop.transmitter_pattern import TransmitterPattern
from rf_prop.types import Attitude, GeoPoint, GroundConstants, TerrainProfile

BY_KEY = {(p.file, p.path): p for p in PARAMETERS}
BOGUS = "zz_not_a_setting"

SITE = {
    "name": "synthetic",
    "reference": {"lat_deg": 54.43, "lon_deg": -2.96},
    "bounds": {"south_deg": 54.40, "north_deg": 54.46, "west_deg": -3.01, "east_deg": -2.91},
    "elevation_sources": [
        {"name": "lidar", "type": "file", "path": "lidar/*.tif", "vertical_datum": "egm2008", "surface": "bare_earth"},
        {"name": "glo30", "type": "copernicus_glo30", "vertical_datum": "egm2008", "surface": "surface"},
    ],
    "default_elevation": ["lidar", "glo30"],
    "ground_type": "wet_ground",
    "clutter": {"clutter_class": "forest", "height_m": 15},
    "refractivity": {"lapse_n_units_per_km": 40.4, "sea_level_n_units": 323.0},
    "imagery_sources": [
        {"name": "tiles", "type": "xyz_tiles", "license": "L", "attribution": "A", "max_zoom": 20, "api_key_env": "KEY",
         "url": "https://example.org/{z}/{x}/{y}?k={api_key}"},
        {"name": "photo", "type": "file", "license": "L", "attribution": "A", "path": "photo.tif"},
    ],
}
SCENARIO = {
    "name": "everything",
    "seed": 7,
    "site": "site.yaml",
    "transmitters": [
        {"id": "a", "lat_deg": 54.43, "lon_deg": -2.96, "height_agl_m": 0.05, "frequency_hz": 173.7e6, "eirp_dbm": -20,
         "polarization": "horizontal", "polarization_loss_max_db": 10,
         "clutter": {"clutter_class": "scrub", "height_m": 2},
         "cover": {"canopy_height_m": 15, "extent_m": 30, "specific_attenuation_db_per_m": 0.05, "max_attenuation_db": 9},
         "pattern": {"enabled": True, "peak_to_peak_db": 8, "harmonics": 3, "elevation_low_deg": 5, "elevation_high_deg": 70,
                     "taper_deg": 15, "measured": [{"order": 1, "amplitude_db": 5.0, "strongest_azimuth_deg": 16}]}},
        # b has nothing optional, so it takes every pattern value from the scenario's section.
        {"id": "b", "lat_deg": 54.431, "lon_deg": -2.961, "height_agl_m": 0.05, "frequency_hz": 173.9e6, "eirp_dbm": -20},
    ],
    "receiver": {"type": "hf_plus", "noise_floor_dbm_per_hz": -160, "cable_loss_db": 1.0,
                 "antenna": {"pattern": "isotropic", "mount": "hanging", "height_below_platform_m": 4.6}},
    "propagation": {"elevation": ["lidar"], "terrain_model": "p1812", "blend_start_m": 200, "blend_end_m": 600,
                    "location_pct": 40, "time_pct": 40, "path_clutter": True},
    "fading": {"enabled": True, "k_factor_db": 6, "shadowing_sigma_db": 5, "shadowing_corr_distance_m": 20,
               "fast_fading_waves": 32, "shadowing_waves": 100},
    "transmitter_pattern": {"enabled": True, "peak_to_peak_db": 12, "harmonics": 4, "elevation_low_deg": 10,
                            "elevation_high_deg": 75, "taper_deg": 8},
}
GROUND = {"relative_permittivity": 15, "conductivity_s_per_m": 0.03}


class Files:
    """Loads a scenario and a site given as dicts, through YAML text and all three readers."""

    def __init__(self, folder):
        self.folder = folder

    def docs(self, param=None):
        d = {"scenario": copy.deepcopy(SCENARIO), "site": copy.deepcopy(SITE)}
        if param is not None and param.section == "ground":
            del d["site"]["ground_type"]
            d["site"]["ground"] = dict(GROUND)
        return d

    def load(self, docs):
        (self.folder / "site.yaml").write_text(yaml.safe_dump(docs["site"]), encoding="utf-8")
        path = self.folder / "scenario.yaml"
        path.write_text(yaml.safe_dump(docs["scenario"]), encoding="utf-8")
        spec = load_scenario(path)
        return spec, read_settings(spec.fading), TransmitterPattern(spec)


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.setenv("RF_PROP_DATA", str(tmp_path / "data"))
    return Files(tmp_path)


def holder(docs, param):
    """The mapping in docs that holds this setting. In a list, the first item that has it."""
    d = docs[param.file]
    for part in param.section.split(".") if param.section else []:
        d = d[part.removesuffix("[]")]
        if part.endswith("[]"):
            d = next((item for item in d if holds(item, param.path.split(part + ".", 1)[1])), d[0])
    return d


def holds(item, rest):
    for part in rest.split("."):
        if part.removesuffix("[]") not in item:
            return False
        item = item[part.removesuffix("[]")]
        if part.endswith("[]"):
            item = item[0]
    return True


def put(docs, param, value):
    holder(docs, param)[param.key] = value


def mappings(d, path=""):
    """(path, mapping) for the file itself and every mapping in it, list items included."""
    yield path, d
    for key, v in d.items():
        sub = f"{path}.{key}" if path else key
        if isinstance(v, dict):
            yield from mappings(v, sub)
        elif isinstance(v, list) and v and isinstance(v[0], dict):
            for item in v:
                yield from mappings(item, sub + "[]")


def accepted_by_loaders(files):
    """{(file, section path): keys}, read from the loaders' own unknown-key messages."""
    found = {}
    for with_constants in (False, True):
        param = parameter("ground.conductivity_s_per_m", "site") if with_constants else None
        for file in ("scenario", "site"):
            for i, (path, _) in enumerate(mappings(files.docs(param)[file])):
                docs = files.docs(param)
                list(mappings(docs[file]))[i][1][BOGUS] = 1
                with pytest.raises(ScenarioError, match=BOGUS) as err:
                    files.load(docs)
                allowed = ast.literal_eval(re.search(r"allowed: (\[.*\])", str(err.value)).group(1))
                found.setdefault((file, path), set()).update(allowed)
    return found


# --- the same settings as the loaders ---------------------------------------------------------------


def test_list_has_exactly_the_keys_the_loaders_accept(files):
    accepted = accepted_by_loaders(files)
    sections = {(s.file, s.path) for s in SECTIONS}
    assert set(accepted) == sections | {("scenario", ""), ("site", "")}
    keys = set()
    for (file, path), names in accepted.items():
        for name in names:
            full = f"{path}.{name}" if path else name
            if (file, full) not in sections and (file, full + "[]") not in sections:
                keys.add((file, full))
    assert keys == set(BY_KEY)
    assert len(BY_KEY) == len(PARAMETERS) and len(sections) == len(SECTIONS)


def test_required_settings_and_sections(files):
    files.load(files.docs())
    for p in PARAMETERS:
        docs = files.docs(p)
        del holder(docs, p)[p.key]
        if p.required or p.path in ("ground_type", "elevation_sources[].path", "transmitter_pattern.peak_to_peak_db",
                                    "imagery_sources[].url", "imagery_sources[].max_zoom", "imagery_sources[].api_key_env",
                                    "imagery_sources[].path"):
            assert p.required or p.required_when, p.path
            with pytest.raises(ScenarioError):
                files.load(docs)
        else:
            files.load(docs)
    for s in SECTIONS:
        if s.path == "ground":
            continue  # one of ground and ground_type; the ground_type case above covers it
        docs = files.docs()
        *parents, last = [part.removesuffix("[]") for part in s.path.split(".")]
        d = docs[s.file]
        for part in parents:
            d = d[part][0] if isinstance(d[part], list) else d[part]
        del d[last]
        if s.path == "transmitter_pattern" or not s.required:
            files.load(docs)
        else:
            with pytest.raises(ScenarioError):
                files.load(docs)


def test_conditional_requirements_the_other_way(files):
    """The cases of `required_when` that the test above does not reach."""
    docs = files.docs()  # a transmitter's own size, when nothing else gives one
    docs["scenario"]["transmitters"] = docs["scenario"]["transmitters"][:1]
    del docs["scenario"]["transmitter_pattern"]["peak_to_peak_db"]
    pattern = docs["scenario"]["transmitters"][0]["pattern"]
    del pattern["measured"]
    files.load(docs)
    del pattern["peak_to_peak_db"]
    with pytest.raises(ScenarioError, match="peak_to_peak_db"):
        files.load(docs)
    for path, item, value in (("elevation_sources", 1, "x.tif"), ("imagery_sources", 0, "x.tif")):
        docs = files.docs()
        docs["site"][path][item]["path"] = value  # a path on a type that takes none
        with pytest.raises(ScenarioError):
            files.load(docs)
    docs = files.docs()  # both a ground type and constants
    docs["site"]["ground"] = dict(GROUND)
    with pytest.raises(ScenarioError, match="exactly one"):
        files.load(docs)


# --- defaults ---------------------------------------------------------------------------------------

# What the loaders give for a setting left out. Transmitter a is index 0.
RESOLVED = {
    "transmitters[].polarization": lambda s, f, t: s.transmitters[0].polarization,
    "transmitters[].polarization_loss_max_db": lambda s, f, t: s.transmitters[0].polarization_loss_max_db,
    "receiver.cable_loss_db": lambda s, f, t: s.receiver.cable_loss_db,
    "receiver.antenna.height_below_platform_m": lambda s, f, t: s.receiver.antenna.height_below_platform_m,
    **{f"propagation.{k}": (lambda s, f, t, k=k: getattr(s.propagation, k))
       for k in ("terrain_model", "blend_start_m", "blend_end_m", "location_pct", "time_pct", "path_clutter")},
    **{f"fading.{k}": (lambda s, f, t, k=k: getattr(f, k)) for k in ("enabled", "fast_fading_waves", "shadowing_waves")},
    "transmitter_pattern.enabled": lambda s, f, t: t.enabled,
    "transmitter_pattern.harmonics": lambda s, f, t: len(t.harmonics("b")),
    **{f"transmitter_pattern.{k}": (lambda s, f, t, k=k: getattr(t.settings("b"), k))
       for k in ("elevation_low_deg", "elevation_high_deg", "taper_deg")},
    "transmitters[].pattern.enabled": lambda s, f, t: t.settings("a").enabled,
}
COVER_GAMMA = "transmitters[].cover.specific_attenuation_db_per_m"  # its default is applied by cover.py


def without(files, path, file="scenario"):
    p = parameter(path, file)
    docs = files.docs(p)
    del holder(docs, p)[p.key]
    return files.load(docs)


def test_every_default_is_the_loaders(files):
    assert {p.path for p in PARAMETERS if p.default is not None} == set(RESOLVED) | {COVER_GAMMA}
    base = files.load(files.docs())
    for path, read in RESOLVED.items():
        default = parameter(path).default
        got = read(*without(files, path))
        assert got == default and type(got) is type(default), path
        if path != "transmitters[].pattern.enabled":  # on in the base file, and off would hide its other values
            if path not in ("propagation.terrain_model",):  # p1812 is the only model built
                assert read(*base) != default, f"{path}: the base file must differ from the default to test it"


def test_defaults_without_a_fixed_number(files):
    """The entries whose default_note describes what happens."""
    noted = {p.path for p in PARAMETERS if p.default_note}
    own = {f"transmitters[].pattern.{k}" for k in ("peak_to_peak_db", "harmonics", "elevation_low_deg", "elevation_high_deg", "taper_deg")}
    assert noted == own | {"propagation.elevation", "transmitters[].cover.extent_m", "transmitters[].cover.max_attenuation_db",
                           "refractivity.lapse_n_units_per_km", "refractivity.sea_level_n_units"}

    spec = without(files, "propagation.elevation")[0]
    assert elevation_order(spec) == spec.site.default_elevation
    assert without(files, "transmitters[].cover.extent_m")[0].transmitters[0].cover.extent_m is None

    # Cover: leaving a value out gives the same loss as the documented one.
    el = np.array([2.0, 10.0, 45.0])
    c = without(files, COVER_GAMMA)[0].transmitters[0].cover
    explicit = replace(c, specific_attenuation_db_per_m=parameter(COVER_GAMMA).default)
    np.testing.assert_array_equal(cover.cover_loss_db(c, 150e6, 0.05, el), cover.cover_loss_db(explicit, 150e6, 0.05, el))
    c = without(files, "transmitters[].cover.max_attenuation_db")[0].transmitters[0].cover
    explicit = replace(c, max_attenuation_db=1.37 * 150**0.42)
    np.testing.assert_allclose(cover.cover_loss_db(c, 150e6, 0.05, el), cover.cover_loss_db(explicit, 150e6, 0.05, el), rtol=1e-12)
    assert 1.37 * 150**0.42 == pytest.approx(11, abs=0.5)

    # A transmitter's own pattern values fall back to the scenario's.
    section = SCENARIO["transmitter_pattern"]
    for k in ("elevation_low_deg", "elevation_high_deg", "taper_deg"):
        assert getattr(without(files, f"transmitters[].pattern.{k}")[2].settings("a"), k) == section[k]
    docs = files.docs()
    docs["scenario"]["transmitters"][0]["pattern"] = {}
    pattern = files.load(docs)[2]
    assert len(pattern.harmonics("a")) == section["harmonics"]
    gain = -pattern.pattern_db("a", np.arange(0, 360, 0.25), 30.0)
    assert gain.max() - gain.min() == pytest.approx(section["peak_to_peak_db"], abs=1e-9)

    docs = files.docs()
    del docs["site"]["refractivity"]
    site = files.load(docs)[0].site
    assert site.refractivity_lapse_n_units_per_km is None and site.sea_level_refractivity_n_units is None
    assert terrain_model.REFERENCE_DN == pytest.approx(40.1, abs=0.05) and terrain_model.REFERENCE_N0 == 315


# --- limits, choices and kinds --------------------------------------------------------------------

STEP = 1e-6


def companions(p, value):
    """Other settings that must move for `value` to be judged on its own limit, not on a rule that
    links it to another setting (south below north, the band plus its fade-out within 90)."""
    k = p.key
    if isinstance(value, str):
        return {}
    if k == "blend_end_m":
        return {"blend_start_m": 0}
    if k == "blend_start_m":
        return {"blend_end_m": 1e13}
    if k == "elevation_low_deg":
        return {"elevation_high_deg": max(value, 0), "taper_deg": STEP / 10}
    if k == "elevation_high_deg":
        return {"elevation_low_deg": min(value, 0), "taper_deg": STEP / 10}
    if k == "taper_deg":
        return {"elevation_low_deg": 0, "elevation_high_deg": 0}
    if p.section == "bounds":
        return {"south_deg": {"north_deg": 1e13}, "north_deg": {"south_deg": -1e13},
                "west_deg": {"east_deg": 1e13}, "east_deg": {"west_deg": -1e13}}[k]
    return {}


def accepts(files, p, value):
    docs = files.docs(p)
    holder(docs, p).update(companions(p, value))
    put(docs, p, value)
    try:
        files.load(docs)
    except ScenarioError:
        return False
    return True


NUMBERS = [p for p in PARAMETERS if p.kind in ("number", "integer")]


@pytest.mark.parametrize("p", NUMBERS, ids=lambda p: f"{p.file}:{p.path}")
def test_limits_are_the_loaders_or_marked_advisory(files, p):
    step = 1 if p.kind == "integer" else STEP
    for name, limit, exclusive, outward, far in (("minimum", p.minimum, p.minimum_exclusive, -1, -10**9),
                                                 ("maximum", p.maximum, p.maximum_exclusive, 1, 10**9)):
        if limit is None:
            assert name not in p.advisory
            assert accepts(files, p, far), f"the loader has a {name} the list does not give"
            continue
        limit = int(limit) if p.kind == "integer" else float(limit)
        assert accepts(files, p, limit - outward * step), "just inside"
        if name in p.advisory:
            assert accepts(files, p, limit + outward * step), f"the loader enforces this {name}: not advisory"
        else:
            assert not accepts(files, p, limit + outward * step), "just outside"
            assert accepts(files, p, limit) is not exclusive, "at the limit"


def test_advisory_marks_are_explained():
    for p in PARAMETERS:
        assert set(p.advisory) <= {"minimum", "maximum", "choices"}, p.path
        assert not p.advisory or p.limits_note, p.path
        assert "choices" not in p.advisory or p.choices, p.path


@pytest.mark.parametrize("p", [p for p in PARAMETERS if p.choices], ids=lambda p: f"{p.file}:{p.path}")
def test_choices_are_the_loaders(files, p):
    assert p.kind == "choice"
    docs = files.docs(p)
    put(docs, p, BOGUS)
    if "choices" in p.advisory:
        files.load(docs)
        return
    with pytest.raises(ScenarioError, match=BOGUS + "|must be") as err:
        files.load(docs)
    listed = re.findall(r"'(\w+)'", re.split(r"one of|must be", str(err.value))[-1])
    assert set(listed) == set(p.choices)
    if p.key == "type":  # each type takes different keys; the base file has one item of each
        assert {item["type"] for item in SITE[p.section.removesuffix("[]")]} == set(p.choices)
        return
    for c in p.choices:
        assert accepts(files, p, c), c


def test_unchecked_choices_are_the_models():
    unchecked = {p.path for p in PARAMETERS if "choices" in p.advisory}
    assert unchecked == {"ground_type", "receiver.antenna.pattern"}
    for name in parameter("ground_type", "site").choices:
        tworay.ground_constants(name, 150e6)
    with pytest.raises(ValueError, match="ground_type"):
        tworay.ground_constants(BOGUS, 150e6)


def test_antenna_pattern_takes_a_name_or_a_file(files):
    p = parameter("receiver.antenna.pattern")
    assert p.accepts_file and [q.path for q in PARAMETERS if q.accepts_file] == [p.path]
    for value in (*p.choices, "mine.csv"):
        docs = files.docs()
        put(docs, p, value)
        got = files.load(docs)[0].receiver.antenna.pattern
        assert got == (value if value in p.choices else str((files.folder / "mine.csv").resolve()))


def test_kinds(files):
    wrong = {"number": "abc", "integer": 1.5, "switch": "maybe", "list": "abc"}
    for p in PARAMETERS:
        assert p.kind in parameters.KINDS and (p.kind == "choice") == bool(p.choices), p.path
        if p.kind in wrong:
            assert not accepts(files, p, wrong[p.kind]), p.path


def test_special_values_and_suggestions_load(files):
    for p in PARAMETERS:
        for text, meaning in p.special_values:
            assert meaning and accepts(files, p, yaml.safe_load(text)) and math.isinf(yaml.safe_load(text)), p.path
        if p.suggested is not None:
            assert p.default is None and p.suggested_source and accepts(files, p, p.suggested), p.path
        if p.suggested_range is not None:
            low, high = p.suggested_range
            assert low <= p.suggested <= high and accepts(files, p, low) and accepts(files, p, high), p.path


# --- what limits_note and has_effect say about the models ---------------------------------------


def test_models_outside_the_advisory_limits():
    d = np.linspace(0.0, 2000.0, 41)
    prof = TerrainProfile(distance_m=d, ground_amsl_m=np.full(41, 50.0), lat_deg=np.full(41, 54.4), lon_deg=np.linspace(-3, -2.97, 41))

    def run(profile=prof, frequency_hz=150e6, **kw):
        return terrain_model.terrain_loss(profile, frequency_hz, 1.0, 60.0, "vertical", **kw)

    assert run().in_validity_range
    f = parameter("transmitters[].frequency_hz")
    loc, time = parameter("propagation.location_pct"), parameter("propagation.time_pct")
    for hz in (f.minimum, f.maximum):
        assert run(frequency_hz=hz).in_validity_range
    for hz in (f.minimum * 0.99, f.maximum * 1.01):
        assert not run(frequency_hz=hz).in_validity_range
    for pct, inside in ((loc.minimum, True), (loc.maximum, True), (0.5, False), (99.5, False)):
        assert run(location_pct=pct).in_validity_range is inside
    for bad in (dict(frequency_hz=0.0), dict(location_pct=0.0), dict(location_pct=100.0),
                dict(time_pct=time.minimum - 0.1), dict(time_pct=time.maximum + 0.1)):
        with pytest.raises(ValueError):
            run(**bad)
    for path, arg in (("refractivity.lapse_n_units_per_km", "refractivity_lapse_n_units_per_km"),
                      ("refractivity.sea_level_n_units", "sea_level_refractivity_n_units")):
        p = parameter(path, "site")
        run(**{arg: p.minimum}), run(**{arg: p.maximum})
        for bad in (p.minimum - 0.1, p.maximum + 0.1):
            with pytest.raises(ValueError):
                run(**{arg: bad})
    with pytest.raises(ValueError):
        run(replace(prof, clutter_height_m=np.full(41, -1.0)))
    with pytest.raises(NotImplementedError):
        run(model="itm")
    for ground in (GroundConstants(0.99, 0.01), GroundConstants(15.0, -0.01)):
        with pytest.raises(ValueError):
            tworay.two_ray(1.0, 60.0, 100.0, 150e6, ground, "vertical")


def test_settings_without_effect_change_no_result(files):
    rasterio = pytest.importorskip("rasterio")
    folder = files.folder / "data" / "synthetic" / "lidar"
    folder.mkdir(parents=True)
    step, n = 1 / 1200, 240
    east, north = np.meshgrid(np.arange(n), np.arange(n))
    heights = (100 + 20 * np.sin(east / 9) * np.cos(north / 7)).astype("float32")
    with rasterio.open(folder / "t.tif", "w", driver="GTiff", width=n, height=n, count=1, dtype="float32", crs="EPSG:4326",
                       transform=rasterio.transform.from_origin(-2.96 - 0.1, 54.43 + 0.1, step, step)) as dst:
        dst.write(heights, 1)

    def powers(docs):
        spec = files.load(docs)[0]
        lk = link.Link(spec)
        return [lk.faded_power(spec.transmitters[0], GeoPoint(54.43 + dlat, -2.96, 250.0), Attitude(0, 0, 0)).faded_power_dbm
                for dlat in (0.001, 0.004, 0.009)]

    base = powers(files.docs())
    assert np.all(np.isfinite(base))
    other = {"receiver.type": "other", "transmitters[].clutter.clutter_class": "urban", "transmitters[].clutter.height_m": 30,
             "clutter.clutter_class": "urban"}
    idle = [p for p in PARAMETERS if not p.has_effect and p.group != "Background pictures"]  # pictures reach the viewer only
    assert {p.path for p in idle} == set(other)
    for p in idle:
        docs = files.docs()
        put(docs, p, other[p.path])
        assert powers(docs) == base, p.path
    docs = files.docs()
    put(docs, parameter("clutter.height_m", "site"), 30)  # the check above can see a change
    assert powers(docs) != base


# --- the entries themselves -----------------------------------------------------------------------


def test_every_entry_is_complete():
    for p in PARAMETERS:
        where = f"{p.file}:{p.path}"
        assert p.file in ("scenario", "site") and p.group in parameters.GROUPS, where
        assert p.label and p.description.endswith("."), where
        assert p.source in parameters.SOURCES and p.source_detail.strip(), where
        assert not (p.required and (p.default is not None or p.required_when)), where
    for g in parameters.GROUPS:
        assert len({p.file for p in PARAMETERS if p.group == g}) == 1, g


def test_units_follow_the_names():
    contract = (Path(__file__).parents[1] / "docs" / "INTERFACES.md").read_text(encoding="utf-8")
    table = re.findall(r"^\| `(_\w+)` \|", contract, flags=re.M)
    assert len(table) >= 10 and set(table) <= set(parameters.UNIT_SUFFIXES)
    dimensionless = {p.key for p in NUMBERS if not p.unit}
    assert dimensionless == {"seed", "harmonics", "order", "fast_fading_waves", "shadowing_waves", "max_zoom", "relative_permittivity"}
    assert parameter("receiver.noise_floor_dbm_per_hz").unit == "dBm/Hz"
    assert parameter("transmitters[].cover.specific_attenuation_db_per_m").unit == "dB/m"
    assert parameter("ground.conductivity_s_per_m", "site").unit == "S/m"


def test_switches():
    for s in SECTIONS:
        for path in s.switches:
            assert parameter(path).kind == "switch"
    assert parameter("fading.k_factor_db").switches == ("fading.enabled",)
    assert parameter("fading.enabled").switches == ()
    assert parameter("transmitters[].pattern.enabled").switches == ("transmitter_pattern.enabled",)
    assert parameter("clutter.height_m", "site").switches == ("propagation.path_clutter",)


# --- the command ------------------------------------------------------------------------------------


def test_params_command_markdown(capsys):
    assert cli.main(["params"]) == 0
    out = capsys.readouterr().out
    rows = [line for line in out.splitlines() if line.startswith("| `")]
    assert [r.split("`")[1] for r in rows] == [p.path for g in parameters.GROUPS for p in PARAMETERS if p.group == g]
    assert all(len(re.findall(r"(?<!\\)\|", r)) == 6 for r in rows)
    assert [line for line in out.splitlines() if line.startswith("## ")] == [
        f"## {g} ({next(p.file for p in PARAMETERS if p.group == g)} file)" for g in parameters.GROUPS]


def test_params_command_json(capsys):
    assert cli.main(["params", "--json"]) == 0

    def no_constants(name):
        raise AssertionError(f"{name} is not valid JSON")

    d = json.loads(capsys.readouterr().out, parse_constant=no_constants)
    assert [(e["file"], e["path"]) for e in d["parameters"]] == [(p.file, p.path) for p in PARAMETERS]
    k = next(e for e in d["parameters"] if e["path"] == "fading.k_factor_db")
    assert (k["unit"], k["suggested"], k["suggested_range"], k["switches"]) == ("dB", 0.0, [-3.0, 2.0], ["fading.enabled"])
    assert len(d["sections"]) == len(SECTIONS) and d["groups"] == list(parameters.GROUPS)
