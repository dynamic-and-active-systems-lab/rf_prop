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
