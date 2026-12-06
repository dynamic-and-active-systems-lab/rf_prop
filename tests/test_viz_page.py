"""Tests for the offline viewer page (uavrt_sim/viz/page.py and the `uavrt-sim view` command)."""

import base64
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest

from uavrt_sim import cli
from uavrt_sim.io import signal_files as sf
from uavrt_sim.viz import core, page

DATA = Path(__file__).parent / "data" / "viz"


class _Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []
        self.data_json = None
        self._in_data = False

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))
        self._in_data = tag == "script" and dict(attrs).get("id") == "uavrt-data"

    def handle_endtag(self, tag):
        self._in_data = False

    def handle_data(self, data):
        if self._in_data:
            self.data_json = (self.data_json or "") + data


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("view")
    sf.write(sf.synthetic_volume(heights_m=(10, 20, 30, 40, 60, 90, 120)), d / "vol.nc")
    sf.write(sf.synthetic_section(), d / "sec.nc")
    rc = cli.main(["view", str(d / "vol.nc"), "--section", str(d / "sec.nc"),
                   "--pulses", str(DATA / "pulses_sample.csv"), "--out", str(d / "page.html")])
    assert rc == 0
    return d


def test_view_writes_one_self_contained_html_file(built):
    html_files = list(built.glob("*.html"))
    assert html_files == [built / "page.html"]
    text = (built / "page.html").read_text(encoding="utf-8")
    p = _Tags()
    p.feed(text)
    fetchers = {"script": "src", "link": "href", "img": "src", "iframe": "src", "source": "src", "embed": "src",
                "object": "data", "audio": "src", "video": "src", "track": "src", "image": "href"}
    for tag, attrs in p.tags:
        for name, value in attrs.items():
            if name in ("src", "href", "srcset", "data", "action", "poster") or name == fetchers.get(tag):
                assert not re.search(r"^\s*(https?:)?//", value or ""), f"<{tag} {name}={value!r}> would be fetched"
        assert tag != "link" or attrs.get("rel") not in ("stylesheet", "preload", "prefetch", "modulepreload")
        assert tag != "base"
    # Every script is inline.
    assert all("src" not in attrs for tag, attrs in p.tags if tag == "script")
    # And no src= attribute outside the scripts' own text points at the network.
    outside_scripts = re.sub(r"<script\b.*?</script>", "", text, flags=re.S | re.I)
    assert not re.search(r"""src\s*=\s*["']?\s*(https?:)?//""", outside_scripts, re.I)
    assert not re.search(r"https?://", outside_scripts)
    # The policy that makes the browser refuse any request the code might still try.
    csp = [a.get("content", "") for t, a in p.tags if t == "meta" and a.get("http-equiv", "").lower() == "content-security-policy"]
    assert csp and "default-src 'none'" in csp[0] and "connect-src" not in csp[0]


def test_page_data_round_trips(built):
    p = _Tags()
    p.feed((built / "page.html").read_text(encoding="utf-8"))
    d = json.loads(p.data_json)
    vol = sf.read(built / "vol.nc")
    power = np.frombuffer(base64.b64decode(d["files"][0]["power"]), dtype="<f4").reshape(vol["received_power_dbm"].shape)
    np.testing.assert_array_equal(power, vol["received_power_dbm"].values)  # NaN in the same places too
    assert d["files"][0]["synthetic"] is True
    assert d["files"][0]["attrs"]["code_version"] == "synthetic"
    assert len(d["sections"]) == 1 and set(d["sections"][0]["components"]) == {"near_loss_db", "far_loss_db", "blend_weight"}
    assert d["sections"][0]["tag_along_m"] == 0.0  # tag-a is at the synthetic section's start
    assert len(d["pulses"]["east_m"]) == 9
    assert d["colorscales"]["power"][0] == [0.0, "#440154"]  # viridis's first color


def test_size_of_a_default_volume_page(built):
    # Two tags, 81 by 81 points, 7 heights: the brief asks for under about 25 MB.
    assert (built / "page.html").stat().st_size < 25e6


def test_difference_view_refuses_mismatched_grids(tmp_path, capsys):
    a = sf.synthetic_volume(n_east=21, n_north=21)
    b = sf.synthetic_volume(n_east=25, n_north=21)
    with pytest.raises(core.GridMismatchError, match="not on the same grid"):
        page.build_page(a, compare=b)
    sf.write(a, tmp_path / "a.nc")
    sf.write(b, tmp_path / "b.nc")
    rc = cli.main(["view", str(tmp_path / "a.nc"), "--compare", str(tmp_path / "b.nc"), "--out", str(tmp_path / "d.html")])
    assert rc == 2
    assert "not on the same grid" in capsys.readouterr().err
    assert not (tmp_path / "d.html").exists()


def test_difference_view_on_matching_grids(tmp_path):
    a = sf.synthetic_volume(n_east=21, n_north=21)
    b = a.copy(deep=True)
    b["received_power_dbm"].values[:] += 2.0
    html = page.build_page(a, compare=b)
    p = _Tags()
    p.feed(html)
    d = json.loads(p.data_json)
    assert len(d["files"]) == 2 and d["ranges"]["diff"] == 2.0


def test_text_in_files_cannot_close_the_data_element():
    a = sf.synthetic_volume(n_east=11, n_north=11)
    a.attrs["scenario_yaml"] = "name: x</script><script>alert(1)</script>"
    html = page.build_page(a)
    assert "alert(1)</script>" not in html
    p = _Tags()
    p.feed(html)
    assert "alert(1)" in json.loads(p.data_json)["files"][0]["attrs"]["scenario_yaml"]


def test_read_pulses_in_the_w1_5_layout():
    p = core.read_pulses(DATA / "pulses_sample.csv")
    assert p.lat_deg.size == 9
    first = (DATA / "pulses_sample.csv").read_text().splitlines()[1].split(",")
    # signal density = snr_db + noise_dbm_per_hz (validation/cumbria/README.md)
    assert p.signal_dbm_per_hz[0] == pytest.approx(float(first[14]) + float(first[17]))
    assert set(p.tag_name) <= {"A", "B"}


def test_view_refuses_a_section_as_the_volume(tmp_path, capsys):
    sf.write(sf.synthetic_section(), tmp_path / "s.nc")
    assert cli.main(["view", str(tmp_path / "s.nc")]) == 2
    assert "section file" in capsys.readouterr().err
