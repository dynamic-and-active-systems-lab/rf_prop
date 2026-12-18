from pathlib import Path

import pytest

from rf_prop.scenario import ScenarioError, load_scenario

ROOT = Path(__file__).resolve().parent / "data"


def test_example_loads():
    s = load_scenario(ROOT / "scenarios" / "example-ponui.yaml")
    assert s.seed == 12345
    assert s.site.name == "ponui"
    assert s.transmitters[0].height_agl_m == 0.05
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
    from rf_prop.scenario import elevation_order, with_elevation

    s = load_scenario(ROOT / "scenarios" / "example-ponui.yaml")
    assert elevation_order(s) == ("glo30",)
    assert s.site.elevation_sources[0].surface == "surface"
    with pytest.raises(ScenarioError, match="unknown elevation source"):
        with_elevation(s, ["linz_lidar"])


def test_site_default_used_when_scenario_does_not_choose(tmp_path):
    from rf_prop.scenario import elevation_order, with_elevation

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
    from rf_prop.scenario import data_dir, load_site

    monkeypatch.setenv("UAVRT_SIM_DATA", str(tmp_path))
    assert data_dir() == tmp_path.resolve()
    site = load_site(ROOT / "sites" / "ponui" / "site.yaml")
    assert site.data_folder == tmp_path.resolve() / "ponui"
    assert site.elevation_sources[1].path == tmp_path.resolve() / "ponui" / "linz_lidar_dem_1m" / "*.tif"


def test_cover_and_path_clutter_load(tmp_path):
    import yaml

    d = yaml.safe_load((ROOT / "scenarios" / "example-ponui.yaml").read_text())
    d["site"] = str(ROOT / "sites" / "ponui" / "site.yaml")
    d["transmitters"][0]["cover"] = {"canopy_height_m": 3, "extent_m": 2.5}
    d.setdefault("propagation", {})["path_clutter"] = True
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(d))
    s = load_scenario(p)
    c = s.transmitters[0].cover
    assert (c.canopy_height_m, c.extent_m, c.specific_attenuation_db_per_m, c.max_attenuation_db) == (3.0, 2.5, None, None)
    assert s.propagation.path_clutter is True
    assert load_scenario(ROOT / "scenarios" / "example-ponui.yaml").propagation.path_clutter is False

    d["transmitters"][0]["cover"] = {"canopy_height_m": 3, "depth_m": 2}
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(ScenarioError, match="depth_m"):
        load_scenario(p)
    d["transmitters"][0]["cover"] = {"canopy_height_m": 3}
    d["propagation"]["path_clutter"] = "yes"
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(ScenarioError, match="path_clutter"):
        load_scenario(p)


def test_data_dir_order(monkeypatch, tmp_path):
    """$RF_PROP_DATA, then the old $UAVRT_SIM_DATA, then ~/rf_prop_data unless only ~/uavrt_sim_data exists."""
    from rf_prop.scenario import data_dir

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("RF_PROP_DATA", raising=False)
    monkeypatch.delenv("UAVRT_SIM_DATA", raising=False)
    assert data_dir() == (home / "rf_prop_data").resolve()
    (home / "uavrt_sim_data").mkdir()
    assert data_dir() == (home / "uavrt_sim_data").resolve()
    (home / "rf_prop_data").mkdir()
    assert data_dir() == (home / "rf_prop_data").resolve()
    monkeypatch.setenv("UAVRT_SIM_DATA", str(tmp_path / "old"))
    assert data_dir() == (tmp_path / "old").resolve()
    monkeypatch.setenv("RF_PROP_DATA", str(tmp_path / "new"))
    assert data_dir() == (tmp_path / "new").resolve()


def test_scenario_from_dict_matches_file_and_names_its_path():
    import yaml

    from rf_prop.scenario import scenario_from_dict

    path = ROOT / "scenarios" / "example-ponui.yaml"
    a = load_scenario(path)
    b = scenario_from_dict(yaml.safe_load(path.read_text()), path)
    assert a == b
    d = yaml.safe_load(path.read_text())
    d["tags"] = d.pop("transmitters")
    with pytest.raises(ScenarioError, match="example-ponui.yaml.*tags"):
        scenario_from_dict(d, path)


def test_cli_extra_commands_replace_builtins(capsys):
    from rf_prop import cli

    seen = []
    assert cli.main(["volume", "x.yaml"], prog="mine", commands={"volume": lambda argv, prog: seen.append((argv, prog)) or 0}) == 0
    assert seen == [(["volume", "x.yaml"], "mine")]
    assert cli.main([], prog="mine") == 0
    assert "usage: mine <command>" in capsys.readouterr().out


# --- imagery sources (docs/INTERFACES.md section 7, task rp1-3) ----------------------------------


def test_ponui_lists_linz_aerial_imagery():
    from rf_prop.scenario import load_site

    site = load_site(ROOT / "sites" / "ponui" / "site.yaml")
    (src,) = site.imagery_sources
    assert (src.name, src.type, src.max_zoom, src.api_key_env) == ("linz_aerial", "xyz_tiles", 22, "LINZ_BASEMAPS_API_KEY")
    assert "{api_key}" in src.url and src.license == "CC BY 4.0" and "LINZ" in src.attribution


def test_sites_without_imagery_still_load():
    from rf_prop.scenario import load_site

    for name in ("cumbria-ambleside", "cumbria-graythwaite"):
        assert load_site(ROOT / "sites" / name / "site.yaml").imagery_sources == ()


def _site_with(tmp_path, imagery: str) -> Path:
    text = (ROOT / "sites" / "cumbria-ambleside" / "site.yaml").read_text() + "\nimagery_sources:\n" + imagery
    p = tmp_path / "site.yaml"
    p.write_text(text)
    return p


def test_file_imagery_path_is_in_the_data_folder(tmp_path):
    from rf_prop.scenario import load_site

    site = load_site(_site_with(tmp_path, "  - {name: ortho, type: file, path: ortho/*.tif, license: CC BY 4.0, attribution: X}\n"))
    assert site.imagery_sources[0].path == site.data_folder / "ortho" / "*.tif"


@pytest.mark.parametrize("entry,match", [
    ("{name: a, type: wms, license: L, attribution: A}", "type"),
    ("{name: hillshade, type: file, path: a.tif, license: L, attribution: A}", "reserved"),
    ("{name: a, type: file, path: a.tif, license: L}", "missing"),
    ("{name: a, type: file, path: a.tif, url: 'https://x/{z}/{x}/{y}', license: L, attribution: A}", "unknown"),
    ("{name: a, type: xyz_tiles, url: 'https://x/{z}/{x}.png', max_zoom: 18, license: L, attribution: A}", "url"),
    ("{name: a, type: xyz_tiles, url: 'https://x/{z}/{x}/{y}.png?k={api_key}', max_zoom: 18, license: L, attribution: A}", "api_key_env"),
    ("{name: a, type: xyz_tiles, url: 'https://x/{z}/{x}/{y}.png', max_zoom: 18, api_key_env: K, license: L, attribution: A}", "api_key_env"),
    ("{name: a, type: xyz_tiles, url: 'https://x/{z}/{x}/{y}.png', max_zoom: 30, license: L, attribution: A}", "max_zoom"),
    ("{name: a, type: xyz_tiles, url: 'https://x/{z}/{x}/{y}.png', max_zoom: 18, api_key: abc, license: L, attribution: A}", "unknown"),
])
def test_bad_imagery_entries_are_rejected(tmp_path, entry, match):
    from rf_prop.scenario import load_site

    with pytest.raises(ScenarioError, match=match):
        load_site(_site_with(tmp_path, f"  - {entry}\n"))


def test_imagery_names_are_unique(tmp_path):
    from rf_prop.scenario import load_site

    e = "  - {name: a, type: file, path: a.tif, license: L, attribution: A}\n"
    with pytest.raises(ScenarioError, match="unique"):
        load_site(_site_with(tmp_path, e + e))
