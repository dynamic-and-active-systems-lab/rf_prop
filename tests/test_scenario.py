from pathlib import Path

import pytest

from uavrt_sim.models.scenario import ScenarioError, load_scenario

ROOT = Path(__file__).resolve().parents[1]


def test_example_loads():
    s = load_scenario(ROOT / "scenarios" / "example-ponui.yaml")
    assert s.seed == 12345
    assert s.site.name == "ponui"
    assert s.tags[0].height_agl_m == 0.05
    assert s.tags[0].extra["pulse"]["width_ms"] == 17
    assert s.receiver.antenna.mount == "hanging"
    assert s.propagation.blend_end_m == 500


def test_misspelled_unit_is_rejected(tmp_path):
    text = (ROOT / "scenarios" / "example-ponui.yaml").read_text().replace("height_agl_m", "height_m")
    text = text.replace("../sites/ponui/site.yaml", str(ROOT / "sites" / "ponui" / "site.yaml"))
    p = tmp_path / "bad.yaml"
    p.write_text(text)
    with pytest.raises(ScenarioError, match="height"):
        load_scenario(p)


def test_elevation_order_default_and_override():
    from uavrt_sim.models.scenario import elevation_order, with_elevation

    s = load_scenario(ROOT / "scenarios" / "example-ponui.yaml")
    assert elevation_order(s) == ("glo30",)
    assert s.site.elevation_sources[0].surface == "surface"
    with pytest.raises(ScenarioError, match="unknown elevation source"):
        with_elevation(s, ["linz_lidar"])


def test_site_default_used_when_scenario_does_not_choose(tmp_path):
    from uavrt_sim.models.scenario import elevation_order, with_elevation

    text = (ROOT / "scenarios" / "example-ponui.yaml").read_text()
    text = text.replace("../sites/ponui/site.yaml", str(ROOT / "sites" / "cumbria-ambleside" / "site.yaml"))
    text = "\n".join(line for line in text.splitlines() if not line.strip().startswith("elevation:"))
    p = tmp_path / "s.yaml"
    p.write_text(text)
    s = load_scenario(p)
    assert elevation_order(s) == ("ea_lidar_dtm_1m", "glo30")
    assert elevation_order(with_elevation(s, ["glo30"])) == ("glo30",)
    lidar = s.site.elevation_sources[1]
    assert lidar.vertical_datum == "odn" and lidar.path.name == "*.tif"
    assert lidar.path.parent == s.site.data_folder / "ea_lidar_dtm_1m"
    assert s.site.refractivity_lapse_n_units_per_km == 40.4


def test_data_dir_follows_environment(monkeypatch, tmp_path):
    from uavrt_sim.models.scenario import data_dir, load_site

    monkeypatch.setenv("UAVRT_SIM_DATA", str(tmp_path))
    assert data_dir() == tmp_path.resolve()
    site = load_site(ROOT / "sites" / "ponui" / "site.yaml")
    assert site.data_folder == tmp_path.resolve() / "ponui"
    assert site.elevation_sources[1].path == tmp_path.resolve() / "ponui" / "linz_lidar_dem_1m" / "*.tif"


def test_cover_and_path_clutter_load(tmp_path):
    import yaml

    d = yaml.safe_load((ROOT / "scenarios" / "example-ponui.yaml").read_text())
    d["site"] = str(ROOT / "sites" / "ponui" / "site.yaml")
    d["tags"][0]["cover"] = {"canopy_height_m": 3, "extent_m": 2.5}
    d.setdefault("propagation", {})["path_clutter"] = True
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(d))
    s = load_scenario(p)
    c = s.tags[0].cover
    assert (c.canopy_height_m, c.extent_m, c.specific_attenuation_db_per_m, c.max_attenuation_db) == (3.0, 2.5, None, None)
    assert s.propagation.path_clutter is True
    assert load_scenario(ROOT / "scenarios" / "example-ponui.yaml").propagation.path_clutter is False

    d["tags"][0]["cover"] = {"canopy_height_m": 3, "depth_m": 2}
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(ScenarioError, match="depth_m"):
        load_scenario(p)
    d["tags"][0]["cover"] = {"canopy_height_m": 3}
    d["propagation"]["path_clutter"] = "yes"
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(ScenarioError, match="path_clutter"):
        load_scenario(p)
