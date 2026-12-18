"""Tests for the offline viewer page (uavrt_sim/viz/page.py and the `uavrt-sim view` command)."""

import base64
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest

from rf_prop import cli
from rf_prop.io import signal_files as sf
from rf_prop.viz import core, page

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


# --- altitude levels and backgrounds (task rp1-3) ---------------------------------------------------


def _data(html: str) -> dict:
    p = _Tags()
    p.feed(html)
    return json.loads(p.data_json)


def test_altitude_volume_and_section_pages(tmp_path):
    sf.write(sf.synthetic_volume(n_east=21, n_north=21, levels="altitude_amsl"), tmp_path / "v.nc")
    sf.write(sf.synthetic_section(levels="altitude_amsl"), tmp_path / "s.nc")
    sf.write(sf.synthetic_section(), tmp_path / "s_agl.nc")
    assert cli.main(["view", str(tmp_path / "v.nc"), "--section", str(tmp_path / "s.nc"), "--section", str(tmp_path / "s_agl.nc"),
                     "--out", str(tmp_path / "p.html")]) == 0
    d = _data((tmp_path / "p.html").read_text(encoding="utf-8"))
    vol = sf.read(tmp_path / "v.nc")
    assert d["levels"] == {"kind": "altitude_amsl", "reference_amsl_m": vol.attrs["reference_amsl_m"],
                           "height_reference": "highest_ground"}
    assert d["grid"]["levels_m"] == list(vol["altitude_amsl_m"].values)
    assert [s["levels"]["kind"] for s in d["sections"]] == ["altitude_amsl", "height_agl"]
    # A synthetic file has no site: no hillshade or imagery, the old relief background.
    assert d["backgrounds"]["layers"] == [] and d["backgrounds"]["initial"] == "relief"


@pytest.fixture(scope="module")
def site_volume(tmp_path_factory):
    """A small computed volume on tests/test_imagery.py's site, with its fixture tiles on disk."""
    import urllib.request

    import test_imagery as ti
    from rf_prop.link import Link
    from rf_prop.maps import volume
    from rf_prop.scenario import load_scenario, load_site

    root = tmp_path_factory.mktemp("site_page")
    mp = pytest.MonkeyPatch()
    mp.setenv("RF_PROP_DATA", str(root / "data"))
    mp.setenv(ti.KEY_ENV, ti.KEY)
    site_path = ti.write_site(root, ti.TILES_YAML)
    (root / "scenario.yaml").write_text(
        "name: imgtest\nseed: 1\nsite: site.yaml\n"
        f"transmitters:\n  - {{id: t, lat_deg: {ti.LAT0 - 0.0005}, lon_deg: {ti.LON0 - 0.001}, height_agl_m: 0.05, "
        "frequency_hz: 150.0e6, eirp_dbm: -20}\n"
        "receiver:\n  type: hf_plus\n  noise_floor_dbm_per_hz: -160\n"
        "  antenna: {pattern: half_wave_dipole, mount: hanging, height_below_platform_m: 4.6}\n")
    sc = load_scenario(root / "scenario.yaml")
    ds = volume.compute_volume(sc, spacing_m=100.0, heights_agl_m=(30.0,), extent_m=600.0, link_model=Link(sc))
    sf.write(ds, root / "v.nc")
    yield root, site_path, load_site, ti, mp
    mp.undo()


def test_page_embeds_hillshade_and_imagery_without_the_key(site_volume, monkeypatch, capsys):
    import urllib.request

    root, site_path, load_site, ti, _ = site_volume
    from rf_prop import imagery

    site = load_site(site_path)
    # Before the tiles are fetched: only the hillshade, and asking for the imagery is refused.
    assert cli.main(["view", str(root / "v.nc"), "--out", str(root / "h.html")]) == 0
    d = _data((root / "h.html").read_text(encoding="utf-8"))
    assert [l["name"] for l in d["backgrounds"]["layers"]] == ["hillshade"] and d["backgrounds"]["initial"] == "hillshade"
    assert cli.main(["view", str(root / "v.nc"), "--basemap", "aerial", "--out", str(root / "x.html")]) == 2
    assert "prefetch" in capsys.readouterr().err
    monkeypatch.setattr(urllib.request, "urlopen", ti.FakeServer())
    imagery.download_tiles(site, site.imagery_sources[0])
    monkeypatch.undo()

    assert cli.main(["view", str(root / "v.nc"), "--out", str(root / "p.html")]) == 0
    printed = capsys.readouterr().out
    assert "aerial imagery" in printed and "3D background mesh: 10 m" in printed
    html = (root / "p.html").read_text(encoding="utf-8")
    assert ti.KEY not in html and ti.KEY_ENV in html  # the variable's name (in the site file text), never its value
    d = _data(html)
    bg = d["backgrounds"]
    assert [l["name"] for l in bg["layers"]] == ["hillshade", "aerial"] and bg["initial"] == "aerial"
    aerial = bg["layers"][1]
    assert aerial["attribution"] == "Test imagery, CC BY 4.0" and aerial["license"] == "CC BY 4.0"
    (im,) = aerial["images"]  # one transmitter, one square
    assert im["src"].startswith("data:image/webp;base64,") and im["px"] == 300
    assert im["width_m"] == pytest.approx(600.0) and im["height_m"] == pytest.approx(600.0)
    vol = sf.read(root / "v.nc")
    assert im["west_m"] == pytest.approx(float(vol["tag_east_m"].values[0]) - 300.0)
    assert im["north_m"] == pytest.approx(float(vol["tag_north_m"].values[0]) + 300.0)
    # The pictures decode, north up: the fixture's green channel falls toward the north.
    from PIL import Image

    img = np.asarray(Image.open(__import__("io").BytesIO(base64.b64decode(im["src"].split(",", 1)[1]))).convert("RGBA"))
    assert img.shape == (300, 300, 4) and img[..., 3].min() == 255 and img[0, 150, 1] < img[-1, 150, 1]
    # The 3D drape: ground and three bytes of color per vertex for each background.
    dr = bg["drape"]
    n = len(dr["east_m"]) * len(dr["north_m"])
    assert len(base64.b64decode(dr["ground"])) == 4 * n
    assert {k: len(base64.b64decode(v)) for k, v in dr["colors"].items()} == {"hillshade": 3 * n, "aerial": 3 * n}
    # Still no network: the policy is the one every page had.
    p = _Tags()
    p.feed(html)
    csp = [a.get("content", "") for t, a in p.tags if t == "meta" and a.get("http-equiv", "").lower() == "content-security-policy"]
    assert csp == ["default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval'; style-src 'unsafe-inline'; img-src data: blob:; "
                   "font-src data:; worker-src blob:"]
    outside_scripts = re.sub(r"<script\b.*?</script>", "", html, flags=re.S | re.I)
    assert not re.search(r"https?://", outside_scripts)
    # The other choices.
    assert cli.main(["view", str(root / "v.nc"), "--basemap", "hillshade", "--out", str(root / "h2.html")]) == 0
    d2 = _data((root / "h2.html").read_text(encoding="utf-8"))["backgrounds"]
    assert [l["name"] for l in d2["layers"]] == ["hillshade", "aerial"] and d2["initial"] == "hillshade"
    assert cli.main(["view", str(root / "v.nc"), "--basemap", "none", "--out", str(root / "n.html")]) == 0
    d3 = _data((root / "n.html").read_text(encoding="utf-8"))["backgrounds"]
    assert d3["layers"] == [] and d3["initial"] == "none"
    assert cli.main(["view", str(root / "v.nc"), "--basemap", "google", "--out", str(root / "g.html")]) == 2
    assert "choose one of ['aerial', 'hillshade', 'none']" in capsys.readouterr().err


def test_site_option_takes_imagery_from_another_site_file(site_volume, tmp_path):
    root, site_path, _, ti, _ = site_volume
    other = tmp_path / "site.yaml"
    other.write_text(site_path.read_text().split("imagery_sources:")[0] + "imagery_sources:\n"
                     "  - {name: ortho, type: file, path: nothing/*.tif, license: L, attribution: A}\n")
    assert cli.main(["view", str(root / "v.nc"), "--site", str(other), "--basemap", "ortho", "--out", str(tmp_path / "o.html")]) == 2
    assert cli.main(["view", str(root / "v.nc"), "--site", str(other), "--out", str(tmp_path / "o.html")]) == 0
    d = _data((tmp_path / "o.html").read_text(encoding="utf-8"))
    assert [l["name"] for l in d["backgrounds"]["layers"]] == ["hillshade"]
