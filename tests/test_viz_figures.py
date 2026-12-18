"""Tests for the paper figures (`uavrt-sim figures`)."""

from rf_prop import cli
from rf_prop.io import signal_files as sf


def test_figures_for_a_synthetic_volume_and_section(tmp_path):
    sf.write(sf.synthetic_volume(n_east=41, n_north=41), tmp_path / "vol.nc")
    sf.write(sf.synthetic_section(), tmp_path / "sec.nc")
    out = tmp_path / "figs"
    assert cli.main(["figures", str(tmp_path / "vol.nc"), str(tmp_path / "sec.nc"), "--out", str(out)]) == 0
    expected = [f"{stem}.{ext}" for stem in ("vol_overhead", "vol_vertical_east", "vol_vertical_north", "sec_section")
                for ext in ("png", "pdf")]
    for name in expected:
        f = out / name
        assert f.exists() and f.stat().st_size > 5000, name
    assert (out / "vol_overhead.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert (out / "sec_section.pdf").read_bytes()[:5] == b"%PDF-"


def test_figures_for_one_tag_and_height(tmp_path):
    sf.write(sf.synthetic_volume(n_east=21, n_north=21), tmp_path / "v.nc")
    assert cli.main(["figures", str(tmp_path / "v.nc"), "--out", str(tmp_path), "--tag", "tag-b", "--height-agl-m", "60"]) == 0
    assert (tmp_path / "v_overhead.pdf").exists()


def test_figures_for_altitude_files(tmp_path):
    sf.write(sf.synthetic_volume(n_east=21, n_north=21, levels="altitude_amsl"), tmp_path / "va.nc")
    sf.write(sf.synthetic_section(levels="altitude_amsl"), tmp_path / "sa.nc")
    assert cli.main(["figures", str(tmp_path / "va.nc"), str(tmp_path / "sa.nc"), "--out", str(tmp_path / "f")]) == 0
    for name in ("va_overhead.png", "va_vertical_east.png", "sa_section.pdf"):
        assert (tmp_path / "f" / name).stat().st_size > 5000, name
