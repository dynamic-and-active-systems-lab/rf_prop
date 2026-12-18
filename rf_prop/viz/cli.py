"""`rf-prop view` and `rf-prop figures` (dispatched from rf_prop/cli.py). Built by uavrt_sim task w2-3."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def _view(argv: list[str], prog: str = "rf-prop") -> int:
    ap = argparse.ArgumentParser(prog=f"{prog} view",
                                 description="Build the offline browser viewer: one HTML file that opens with no internet.")
    ap.add_argument("volume", help="signal volume file (.nc)")
    ap.add_argument("--section", action="append", default=[], metavar="FILE", help="signal section file; repeat for several")
    ap.add_argument("--pulses", metavar="CSV", help="measured pulses in the layout of validation/cumbria/pulses.csv")
    ap.add_argument("--compare", metavar="FILE", help="a second volume on the same grid; the page shows it minus the first")
    ap.add_argument("--out", metavar="HTML", help="where to write the page (default: beside the volume, .html)")
    ap.add_argument("--basemap", metavar="NAME",
                    help="background under the signal: one of the site's imagery sources, 'hillshade' or 'none' (default: "
                    "the first imagery source with data on disk, else hillshade). The hillshade and the imagery are both "
                    "embedded when there is imagery, and the page switches between them")
    ap.add_argument("--basemap-resolution-m", type=float, default=2.0, metavar="M",
                    help="meters per pixel of the background pictures (default 2)")
    ap.add_argument("--site", metavar="FILE",
                    help="site file to take the elevation data and imagery from (default: the copy of the site file "
                    "inside the volume, which a volume made before its site listed imagery lacks)")
    a = ap.parse_args(argv)

    from ..io import signal_files
    from . import basemap, core, page

    t0 = time.perf_counter()
    vol_path = Path(a.volume)
    vol = signal_files.read(vol_path)
    if vol.attrs["uavrt_sim_schema"] != signal_files.VOLUME_SCHEMA:
        print(f"{prog} view: {vol_path} is a section file; give a volume first and the section with --section", file=sys.stderr)
        return 2
    compare = None
    if a.compare:
        compare = signal_files.read(a.compare)
        try:
            core.check_same_grid(vol, compare)
        except core.GridMismatchError as exc:
            print(f"{prog} view: {exc}", file=sys.stderr)
            return 2
    sections = [signal_files.read(s) for s in a.section]
    for s, sp in zip(sections, a.section):
        if s.attrs["uavrt_sim_schema"] != signal_files.SECTION_SCHEMA:
            print(f"{prog} view: {sp} is not a section file", file=sys.stderr)
            return 2
    pulses = core.read_pulses(a.pulses) if a.pulses else None
    if not (a.basemap_resolution_m > 0):
        print(f"{prog} view: --basemap-resolution-m must be positive", file=sys.stderr)
        return 2
    try:
        site = basemap.site_for_volume(vol, a.site)
        backgrounds = basemap.build(vol, a.basemap, a.basemap_resolution_m, site)
    except basemap.BasemapError as exc:
        print(f"{prog} view: {exc}", file=sys.stderr)
        return 2
    for note in backgrounds.notes:
        print(f"note: {note}")
    html = page.build_page(vol, sections=sections, pulses=pulses, compare=compare, title=vol_path.name,
                           volume_label=vol_path.name, compare_label=Path(a.compare).name if a.compare else "",
                           section_labels=[Path(s).name for s in a.section], backgrounds=backgrounds)
    out = Path(a.out) if a.out else vol_path.with_suffix(".html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    size_mb = out.stat().st_size / 1e6
    print(f"wrote {out} ({size_mb:.1f} MB, {time.perf_counter() - t0:.1f} s)")
    for layer in backgrounds.layers:
        kb = sum(im["bytes"] for im in layer.images) / 1e3
        print(f"background {layer.label}: {len(layer.images)} picture(s) of {layer.images[0]['px']} pixels a side, "
              f"{kb:.0f} kB" + (f"; {layer.attribution}" if layer.attribution else ""))
    if backgrounds.layers:
        print(f"3D background mesh: {backgrounds.drape_resolution_m:g} m between vertices")
    if size_mb > 25:
        print("warning: the page is over 25 MB and may be slow to open", file=sys.stderr)
    return 0


def _figures(argv: list[str], prog: str = "rf-prop") -> int:
    ap = argparse.ArgumentParser(prog=f"{prog} figures", description="Draw figures for papers (PNG and PDF).")
    ap.add_argument("files", nargs="+", help="signal volume or section files (.nc)")
    ap.add_argument("--out", required=True, metavar="FOLDER", help="folder for the figures")
    ap.add_argument("--tag", default="strongest", help="tag id for volume figures, or 'strongest' (default)")
    ap.add_argument("--height-agl-m", type=float, default=None,
                    help="height above the ground for the overhead figure (nearest stored level; default the lowest); "
                    "for a volume on altitude levels, an altitude above sea level")
    a = ap.parse_args(argv)

    from . import figures

    for f in a.files:
        for p in figures.write_figures(f, a.out, tag=a.tag, height_agl_m=a.height_agl_m):
            print(f"wrote {p}")
    return 0


def main(argv: list[str] | None = None, *, prog: str = "rf-prop") -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "view":
        return _view(argv[1:], prog)
    if argv and argv[0] == "figures":
        return _figures(argv[1:], prog)
    print(f"usage: {prog} view <volume> [options] | {prog} figures <file>... --out <folder>", file=sys.stderr)
    return 2
