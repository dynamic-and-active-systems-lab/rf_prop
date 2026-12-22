"""The `rf-prop` command.

Each group of commands lives in its own module; this file only dispatches to them. Every module
named here has main(argv, *, prog=...), so a project with its own scenario format (uavrt_sim)
can reuse them under its own command name.
"""

from __future__ import annotations

import importlib
import sys

# subcommand: (module providing main(argv, *, prog), the optional install it needs, one-line help)
COMMANDS = {
    "prefetch": ("rf_prop.maps.cli", None, "download everything a site needs, for offline use"),
    "volume": ("rf_prop.maps.cli", None, "compute a signal volume for a scenario"),
    "section": ("rf_prop.maps.cli", None, "compute a signal cross-section along a line"),
    "export": ("rf_prop.maps.cli", None, "write GeoTIFF and KMZ slices of a volume"),
    "params": ("rf_prop.parameters", None, "list every setting, its unit, default and where its value comes from"),
    "view": ("rf_prop.viz.cli", "viz", "build the offline browser viewer for a volume"),
    "figures": ("rf_prop.viz.cli", "viz", "draw paper figures from a volume or section"),
}


def main(argv: list[str] | None = None, *, prog: str = "rf-prop", commands: dict | None = None) -> int:
    """Dispatch one subcommand. commands maps a subcommand to a callable taking (argv, prog), to
    add or replace subcommands (uavrt_sim passes its own scenario loader this way)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = commands or {}
    if argv and argv[0] in extra:
        return int(extra[argv[0]](argv, prog) or 0)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print(f"usage: {prog} <command> [options]\n\ncommands:")
        for name, (_, _, text) in COMMANDS.items():
            print(f"  {name:10s} {text}")
        return 0 if (not argv or argv[0] in ("-h", "--help")) else 2
    module, extra_name, _ = COMMANDS[argv[0]]
    try:
        mod = importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if extra_name and exc.name in ("plotly", "matplotlib"):
            print(f"{prog} {argv[0]}: needs the optional packages: pip install 'rf_prop[{extra_name}]'", file=sys.stderr)
            return 2
        raise
    return int(mod.main(argv, prog=prog) or 0)


if __name__ == "__main__":
    sys.exit(main())
