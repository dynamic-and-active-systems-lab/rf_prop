"""The prefetch, volume, section and export subcommands of `rf-prop` (dispatched by rf_prop/cli.py).

main(argv) takes the whole argument list, subcommand first. A project with its own scenario
format (uavrt_sim) calls main with its own scenario_loader and program name.
Output files go to data_dir()/runs/<scenario name>/<UTC time>/ (docs/INTERFACES.md section 7),
outside the repository. Messages for the person running the command go to standard output;
progress goes to the log.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from ..io import signal_files
from ..scenario import data_dir, load_scenario
from . import export as export_mod
from . import prefetch as prefetch_mod
from . import provenance
from . import volume as volume_mod


def _floats(text: str) -> list[float]:
    try:
        return [float(v) for v in text.replace(" ", "").split(",") if v]
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"expected comma-separated numbers, got {text!r}") from e


def _lat_lon(text: str) -> tuple[float, float]:
    v = _floats(text)
    if len(v) != 2:
        raise argparse.ArgumentTypeError(f"expected LAT,LON in degrees, got {text!r}")
    return v[0], v[1]


def _add_level_options(sp: argparse.ArgumentParser, where: str) -> None:
    sp.add_argument("--heights-above", choices=volume_mod.HEIGHTS_ABOVE, default="ground",
                    help="ground (default): --heights-m are above the ground below each point, following the terrain. "
                    f"highest: they are altitudes above the highest ground {where}, the same altitude everywhere, "
                    "as a flight at one altitude flies")
    sp.add_argument("--reference-amsl-m", type=float, metavar="M",
                    help="take --heights-m above this altitude above sea level (EGM2008) instead, for example a "
                    "take-off point's ground; implies altitude levels")


def run_folder(scenario_name: str) -> Path:
    stamp = provenance.utc_now().strftime("%Y%m%dT%H%M%SZ")
    return data_dir() / "runs" / scenario_name / stamp


def _parser(prog: str = "rf-prop") -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog, description="Signal volumes, cross-sections and map exports.")
    p.add_argument("-v", "--verbose", action="store_true", help="log progress and model details")
    sub = p.add_subparsers(dest="command", required=True)

    pf = sub.add_parser("prefetch", help="download everything a site needs, then check it opens offline",
                        description="Download every elevation tile and PROJ grid that a scenario's elevation sources "
                        "(or, for a site file, all of the site's sources) need, then open them again with the "
                        "network blocked to prove nothing is missing.")
    pf.add_argument("file", help="a scenario file or a site file")

    heights_help = f"drone antenna heights above the ground below it, comma-separated (default {','.join(f'{h:g}' for h in volume_mod.DEFAULT_HEIGHTS_AGL_M)})"
    vo = sub.add_parser("volume", help="compute a signal volume for a scenario",
                        description="Evaluate the link model on a grid around every tag, at several heights above "
                        "the ground, drone level and heading north, and write a signal volume file.")
    vo.add_argument("scenario", help="scenario file")
    vo.add_argument("--spacing-m", type=float, default=volume_mod.DEFAULT_SPACING_M,
                    help=f"grid spacing, meters (default {volume_mod.DEFAULT_SPACING_M:g})")
    vo.add_argument("--heights-m", type=_floats, default=list(volume_mod.DEFAULT_HEIGHTS_AGL_M), help=heights_help)
    vo.add_argument("--extent-m", type=float, default=volume_mod.DEFAULT_EXTENT_M,
                    help=f"side of the square computed around each tag, meters (default {volume_mod.DEFAULT_EXTENT_M:g})")
    _add_level_options(vo, "on the grid (over every tag's square)")
    vo.add_argument("--components", action="store_true",
                    help="also store the near and far losses, the blend weight and the antenna gain")
    vo.add_argument("--workers", type=int, default=volume_mod.default_workers(),
                    help=f"processes to use (default {volume_mod.default_workers()}, every core but two)")
    vo.add_argument("--out", type=Path, help="write here instead of data_dir()/runs/<scenario>/<UTC time>/signal_volume.nc")

    se = sub.add_parser("section", help="compute a signal cross-section along a line from a tag",
                        description="Evaluate the link model along a line starting at a tag, with the terrain "
                        "profile under it, and write a signal section file.")
    se.add_argument("scenario", help="scenario file")
    se.add_argument("--transmitter", "--tag", dest="tag", help="transmitter id (default: the scenario's first)")
    se.add_argument("--to", type=_lat_lon, metavar="LAT,LON", help="end of the line, degrees")
    se.add_argument("--azimuth-deg", type=float, help="direction of the line, degrees clockwise from true north")
    se.add_argument("--length-m", type=float, help="length of the line, meters (with --azimuth-deg)")
    se.add_argument("--spacing-m", type=float, default=volume_mod.DEFAULT_SECTION_SPACING_M,
                    help=f"point spacing, meters, at most {volume_mod.SECTION_MAX_SPACING_M:g} (default {volume_mod.DEFAULT_SECTION_SPACING_M:g})")
    se.add_argument("--heights-m", type=_floats, default=list(volume_mod.DEFAULT_HEIGHTS_AGL_M), help=heights_help)
    _add_level_options(se, "on the line")
    se.add_argument("--components", action="store_true",
                    help="also store the near and far losses, the blend weight and the antenna gain")
    se.add_argument("--out", type=Path, help="write here instead of data_dir()/runs/<scenario>/<UTC time>/signal_section_<tag>.nc")

    ex = sub.add_parser("export", help="write GeoTIFF and KMZ slices of a volume",
                        description="Write a GeoTIFF for each tag at each height (or the one asked for) and one KMZ "
                        "for Google Earth, from a signal volume file. Nothing is recomputed.")
    ex.add_argument("volume", type=Path, help="signal volume file (.nc)")
    ex.add_argument("--height-m", type=float, help="only this level: one of the volume's heights above the ground, or for "
                    "a volume on altitude levels one of its altitudes above sea level (or a height above its reference)")
    ex.add_argument("--out-dir", type=Path, help="default: an export folder beside the volume file")
    return p


def _altitude_line(ds) -> str:
    alts = ", ".join(f"{v:.1f}" for v in ds["altitude_amsl_m"].values)
    ref = "highest ground" if ds.attrs["height_reference"] == "highest_ground" else "given reference"
    return (f"altitude levels {alts} m above sea level ({ref} {ds.attrs['reference_amsl_m']:.1f} m); "
            f"{ds.attrs['points_below_ground_clearance']} points less than 1 m above the ground left NaN")


def main(argv: list[str] | None = None, *, prog: str = "rf-prop", scenario_loader=None) -> int:
    """Run one subcommand. scenario_loader reads scenario files (default rf_prop's load_scenario)."""
    args = _parser(prog).parse_args(list(sys.argv[1:] if argv is None else argv))
    load = scenario_loader or load_scenario
    # Progress from this package always; model details only with --verbose.
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("rf_prop.maps").setLevel(logging.INFO)

    if args.command == "prefetch":
        result = prefetch_mod.prefetch(args.file, scenario_loader=load)
        print("\n".join(result.lines()))
        return 0

    if args.command == "volume":
        sc = load(args.scenario)
        t0 = time.perf_counter()
        ds = volume_mod.compute_volume(sc, spacing_m=args.spacing_m, heights_agl_m=args.heights_m, extent_m=args.extent_m,
                                       components=args.components, workers=args.workers,
                                       heights_above=args.heights_above, reference_amsl_m=args.reference_amsl_m)
        dt = time.perf_counter() - t0
        out = args.out or run_folder(sc.name) / "signal_volume.nc"
        signal_files.write(ds, out)
        n = int(ds.attrs["link_evaluations"])
        print(f"wrote {out}")
        print(f"{n} link evaluations in {dt:.1f} s with {args.workers} process(es) "
              f"({1e3 * dt / max(n, 1):.2f} ms each, wall clock); {ds.attrs['points_not_evaluated']} not evaluated (NaN)")
        if "reference_amsl_m" in ds.attrs:
            print(_altitude_line(ds))
        return 0

    if args.command == "section":
        sc = load(args.scenario)
        tag = args.tag or sc.transmitters[0].id
        if (args.to is None) == (args.azimuth_deg is None and args.length_m is None):
            print(f"{prog} section: give either --to LAT,LON or both --azimuth-deg and --length-m", file=sys.stderr)
            return 2
        ds = volume_mod.compute_section(sc, tag, to_lat_lon=args.to, azimuth_deg=args.azimuth_deg, length_m=args.length_m,
                                        spacing_m=args.spacing_m, heights_agl_m=args.heights_m, components=args.components,
                                        heights_above=args.heights_above, reference_amsl_m=args.reference_amsl_m)
        out = args.out or run_folder(sc.name) / f"signal_section_{tag}.nc"
        signal_files.write(ds, out)
        print(f"wrote {out}")
        print(f"{ds.sizes['along']} points over {ds.attrs['length_m']:.0f} m at azimuth {ds.attrs['azimuth_deg']:.1f} deg; "
              f"{ds.attrs['points_not_evaluated']} not evaluated (NaN)")
        if "reference_amsl_m" in ds.attrs:
            print(_altitude_line(ds))
        return 0

    if args.command == "export":
        paths = export_mod.export(args.volume, args.out_dir, args.height_m)
        print("\n".join(f"wrote {p}" for p in paths))
        return 0
    return 2
