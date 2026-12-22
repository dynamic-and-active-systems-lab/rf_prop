"""The interface contract, as a test. Owned by the coordinator; tasks never edit it.

uavrt_sim and other projects build on these names: a change here is a breaking change for
them and needs a new major version (docs/INTERFACES.md, "Versions").

Checks that every public function in docs/INTERFACES.md exists with exactly the agreed argument
names, in order. Passes for stubs and must keep passing once a module is implemented. If a task
believes a signature is wrong, it says so in its report (docs/reports/) instead of changing it.
"""

import inspect

import pytest

from rf_prop import antenna, blend, fading, geometry, link, rng, scenario, terrain, terrain_model, tworay

CONTRACT = {
    geometry: {
        "geodetic_to_enu": ["lat_deg", "lon_deg", "amsl_m", "origin"],
        "enu_to_geodetic": ["east_m", "north_m", "up_m", "origin"],
        "ground_distance_m": ["lat1_deg", "lon1_deg", "lat2_deg", "lon2_deg"],
        "azimuth_deg": ["lat1_deg", "lon1_deg", "lat2_deg", "lon2_deg"],
        "look_angles": ["observer", "target"],
        "body_to_enu": ["attitude"],
    },
    terrain: {
        "ensure_dem": ["site", "source_names"],
        "terrain_profile": ["dem", "tag_lat_deg", "tag_lon_deg", "drone_lat_deg", "drone_lon_deg", "clutter", "spacing_m"],
    },
    tworay: {
        "ground_constants": ["ground_type", "frequency_hz"],
        "reflection_coefficient": ["grazing_angle_deg", "frequency_hz", "ground", "polarization"],
        "two_ray": [
            "tx_height_agl_m", "rx_height_agl_m", "ground_distance_m", "frequency_hz",
            "ground", "polarization", "tx_amplitude_gain", "rx_amplitude_gain",
        ],
    },
    terrain_model: {
        "terrain_loss": [
            "profile", "frequency_hz", "tx_height_agl_m", "rx_height_agl_m", "polarization",
            "location_pct", "time_pct", "model", "refractivity_lapse_n_units_per_km",
            "sea_level_refractivity_n_units",
        ],
    },
    antenna: {
        "isotropic": [],
        "half_wave_dipole": [],
        "short_dipole": [],
        "load_pattern_csv": ["path"],
        "antenna_axes_enu": ["mount", "attitude", "swing_tilt_deg", "swing_azimuth_deg"],
        "gain_toward": ["pattern", "axes_enu", "direction_east", "direction_north", "direction_up"],
    },
    blend: {
        "blend_weight": ["ground_distance_m", "start_m", "end_m"],
        "blend_loss_db": ["near_loss_db", "far_loss_db", "ground_distance_m", "start_m", "end_m"],
    },
    rng: {"stream": ["seed", "name"]},
    scenario: {
        "load_site": ["path"],
        "load_scenario": ["path"],
        "elevation_order": ["scenario"],
        "with_elevation": ["scenario", "names"],
        "data_dir": [],
        "scenario_from_dict": ["d", "path"],
    },
    link: {"received_power": ["scenario", "transmitter", "platform", "attitude"]},
    fading: {
        "shadowing_correlation": ["corr_distance_m", "lat_deg", "lon_deg"],
        "shadowing_covariance_db2": ["sigma_db", "corr_distance_m", "lat_deg", "lon_deg"],
    },
}

CASES = [(mod, name, params) for mod, funcs in CONTRACT.items() for name, params in funcs.items()]


@pytest.mark.parametrize("mod,name,params", CASES, ids=[f"{m.__name__.split('.')[-1]}.{n}" for m, n, _ in CASES])
def test_signature(mod, name, params):
    fn = getattr(mod, name, None)
    assert fn is not None, f"{mod.__name__}.{name} is missing"
    assert list(inspect.signature(fn).parameters) == params


def test_dem_methods():
    assert list(inspect.signature(terrain.Dem.from_site).parameters) == ["site", "source_names"]
    assert list(inspect.signature(terrain.Dem.elevation_amsl_m).parameters) == ["self", "lat_deg", "lon_deg"]
    assert list(inspect.signature(terrain.Dem.source_name).parameters) == ["self", "lat_deg", "lon_deg"]
    assert isinstance(inspect.getattr_static(terrain.Dem, "resolution_m"), property)


def test_link_class():
    assert list(inspect.signature(link.Link).parameters) == ["scenario", "dem"]
    assert list(inspect.signature(link.Link.received_power).parameters) == ["self", "transmitter", "platform", "attitude"]


def test_spec_fields():
    def fields(cls):
        return list(cls.__dataclass_fields__)

    assert fields(scenario.TransmitterSpec) == ["id", "position", "height_agl_m", "frequency_hz", "eirp_dbm",
                                                "polarization", "polarization_loss_max_db", "clutter", "cover", "pattern"]
    assert fields(scenario.CoverSpec) == ["canopy_height_m", "extent_m", "specific_attenuation_db_per_m", "max_attenuation_db"]
    assert fields(scenario.AntennaSpec) == ["pattern", "mount", "height_below_platform_m"]
    assert fields(scenario.ReceiverSpec) == ["type", "noise_floor_dbm_per_hz", "cable_loss_db", "antenna"]
    assert fields(scenario.ScenarioSpec) == ["name", "path", "seed", "site", "transmitters", "receiver", "propagation", "fading",
                                                 "transmitter_pattern"]
    lr = fields(link.LinkResult)
    for name in ("received_power_dbm", "ground_distance_m", "slant_range_m", "elevation_at_rx_deg", "azimuth_rx_to_tx_deg",
                 "tx_ground_amsl_m", "rx_height_above_tx_ground_m", "rx_gain_direct_dbi", "near_loss_db", "far_loss_db",
                 "blend_weight", "blended_loss_db", "polarization_loss_db", "cable_loss_db", "tx_cover_loss_db",
                 "shadowing_db", "fading_db", "pattern_db"):
        assert name in lr, name


def test_fading_api():
    """Section 13: fading and shadowing."""
    assert list(inspect.signature(fading.FadingField).parameters) == ["scenario"]
    assert isinstance(inspect.getattr_static(fading.FadingField, "enabled"), property)
    assert list(inspect.signature(fading.FadingField.shadowing_db).parameters) == ["self", "transmitter_id", "lat_deg", "lon_deg"]
    assert list(inspect.signature(fading.FadingField.fast_fading_db).parameters) == [
        "self", "transmitter_id", "lat_deg", "lon_deg", "amsl_m"]
    assert list(inspect.signature(link.Link.faded_power).parameters) == ["self", "transmitter", "platform", "attitude"]
    assert isinstance(inspect.getattr_static(link.LinkResult, "faded_power_dbm"), property)


def test_transmitter_pattern_api():
    """Section 15: the transmitter pattern."""
    from rf_prop import transmitter_pattern
    assert list(inspect.signature(transmitter_pattern.TransmitterPattern).parameters) == ["scenario"]
    assert isinstance(inspect.getattr_static(transmitter_pattern.TransmitterPattern, "enabled"), property)
    assert list(inspect.signature(transmitter_pattern.TransmitterPattern.harmonics).parameters) == ["self", "transmitter_id"]
    assert list(inspect.signature(transmitter_pattern.TransmitterPattern.pattern_db).parameters) == [
        "self", "transmitter_id", "azimuth_deg", "elevation_deg"]


def test_batch_api():
    """Section 14: the batched link call, its result, the covariance method and the error."""
    import rf_prop

    params = inspect.signature(link.Link.received_power_batch).parameters
    assert list(params) == ["self", "transmitter", "tx_lat_deg", "tx_lon_deg", "platform_lat_deg",
                            "platform_lon_deg", "platform_amsl_m", "attitude", "null_floor_dbm", "outside", "workers"]
    assert params["attitude"].default is None
    for name, default in (("null_floor_dbm", None), ("outside", "raise"), ("workers", None)):
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY and params[name].default == default
    names = set(link.BatchResult.__dataclass_fields__)
    assert {"received_power_dbm", "near_loss_db", "far_loss_db", "blend_weight", "valid", "at_floor"} <= names
    assert list(inspect.signature(fading.FadingField.shadowing_covariance_db2).parameters) == ["self", "lat_deg", "lon_deg"]
    assert issubclass(terrain.OutsideTerrainError, ValueError)
    assert isinstance(rf_prop.__version__, str)
    assert callable(link.Link.close) and hasattr(link.Link, "__enter__") and hasattr(link.Link, "__exit__")


def test_cli_dispatches_known_commands():
    from rf_prop import cli

    assert set(cli.COMMANDS) == {"prefetch", "volume", "section", "export", "view", "figures"}
    assert cli.main([]) == 0


def test_signal_file_layout_names():
    from rf_prop.io import signal_files as sf

    assert sf.VOLUME_SCHEMA == "signal_volume/1" and sf.SECTION_SCHEMA == "signal_section/1"


def test_ground_types_unchanged():
    assert tworay.GROUND_TYPES == ("sea_water", "fresh_water", "wet_ground", "medium_dry_ground", "very_dry_ground")
