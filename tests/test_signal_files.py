import numpy as np
import pytest

xr = pytest.importorskip("xarray")
pytest.importorskip("h5netcdf")

from rf_prop.io import signal_files as sf  # noqa: E402


def test_synthetic_volume_round_trip(tmp_path):
    ds = sf.synthetic_volume()
    p = sf.write(ds, tmp_path / "v.nc")
    back = sf.read(p)
    assert back.attrs["uavrt_sim_schema"] == sf.VOLUME_SCHEMA
    np.testing.assert_array_equal(back["received_power_dbm"].values, ds["received_power_dbm"].values)
    assert list(back["tag_id"].values) == ["tag-a", "tag-b"]


def test_synthetic_section_round_trip(tmp_path):
    back = sf.read(sf.write(sf.synthetic_section(), tmp_path / "s.nc"))
    assert back.attrs["uavrt_sim_schema"] == sf.SECTION_SCHEMA
    assert back["received_power_dbm"].dims == ("height_agl", "along")


def test_validation_lists_problems():
    ds = sf.synthetic_volume().drop_vars("ground_amsl_m")
    ds["received_power_dbm"].attrs.pop("units")
    with pytest.raises(sf.SignalFileError, match="missing ground_amsl_m.*received_power_dbm has no units|received_power_dbm has no units.*missing ground_amsl_m"):
        sf.validate_volume(ds)


def test_not_a_signal_file(tmp_path):
    p = tmp_path / "x.nc"
    xr.Dataset({"a": ("x", [1.0])}).to_netcdf(p, engine="h5netcdf")
    with pytest.raises(sf.SignalFileError, match="not a uavrt_sim signal file"):
        sf.read(p)


@pytest.mark.parametrize("make", [sf.synthetic_volume, sf.synthetic_section])
def test_synthetic_altitude_files_round_trip(tmp_path, make):
    ds = make(levels="altitude_amsl")
    back = sf.read(sf.write(ds, tmp_path / "a.nc"))
    assert sf.level_kind(back) == "altitude_amsl" and sf.level_coord(back) == "altitude_amsl_m"
    assert back.attrs["height_reference"] == "highest_ground"
    assert back["received_power_dbm"].dims[-2 if make is sf.synthetic_section else 1] == "altitude_amsl"
    np.testing.assert_array_equal(back["received_power_dbm"].values, ds["received_power_dbm"].values)


def test_files_without_a_levels_attribute_are_ground_levels():
    ds = sf.synthetic_volume()
    assert "levels" not in ds.attrs and sf.level_kind(ds) == "height_agl"
