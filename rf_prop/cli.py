"""The `uavrt-sim` command. Owned by the coordinator.

Each task's commands live in its own module; this file only dispatches to them, so tasks never
edit it. A subcommand whose module is not written yet says which task provides it.
"""

from __future__ import annotations

import importlib
import sys

# subcommand: (module providing main(argv), task that writes it, one-line help)
COMMANDS = {
    "prefetch": ("uavrt_sim.maps.cli", "w2-1", "download everything a site needs, for offline use"),
    "volume": ("uavrt_sim.maps.cli", "w2-1", "compute a signal volume for a scenario"),
    "section": ("uavrt_sim.maps.cli", "w2-1", "compute a signal cross-section along a line"),
    "export": ("uavrt_sim.maps.cli", "w2-1", "write GeoTIFF and KMZ slices of a volume"),
    "view": ("uavrt_sim.viz.cli", "w2-3", "build the offline browser viewer for a volume"),
    "figures": ("uavrt_sim.viz.cli", "w2-3", "draw paper figures from a volume or section"),
}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print("usage: uavrt-sim <command> [options]\n\ncommands:")
        for name, (_, _, text) in COMMANDS.items():
            print(f"  {name:10s} {text}")
        return 0 if (not argv or argv[0] in ("-h", "--help")) else 2
    module, task, _ = COMMANDS[argv[0]]
    try:
        mod = importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name and module.startswith(exc.name):
            print(f"uavrt-sim {argv[0]}: not built yet (task {task} provides {module})", file=sys.stderr)
            return 2
        raise
    return int(mod.main(argv) or 0)


if __name__ == "__main__":
    sys.exit(main())
