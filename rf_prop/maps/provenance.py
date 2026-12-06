"""The attributes that make a signal file say what made it (docs/INTERFACES.md section 7)."""

from __future__ import annotations

import datetime as _dt
import subprocess
from importlib import metadata
from pathlib import Path

import yaml

from ..models.scenario import ScenarioSpec, elevation_order
from ..models.types import Attitude

LEVEL_NORTH = Attitude(roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0)


def utc_now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0)


def code_version() -> str:
    """Package version plus the git commit of the code that ran, with '-dirty' for local edits."""
    try:
        version = metadata.version("uavrt_sim")
    except metadata.PackageNotFoundError:
        version = "unknown"
    here = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(
            ["git", "-C", str(here), "describe", "--always", "--dirty", "--abbrev=12"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = "no git"
    return f"uavrt_sim {version}, git {commit}"


def _read_text(path: Path | None) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8") if path is not None else None
    except OSError:
        return None


def scenario_texts(scenario: ScenarioSpec) -> tuple[str, str]:
    """(scenario file text, site file text). A scenario built in code gets a note instead."""
    sc_text = _read_text(scenario.path)
    site_text = None
    if sc_text is not None:
        try:
            site_rel = yaml.safe_load(sc_text).get("site")
            site_text = _read_text((Path(scenario.path).parent / site_rel).resolve()) if site_rel else None
        except (yaml.YAMLError, AttributeError, TypeError):
            site_text = None
    if site_text is None:
        site_text = _read_text(Path(scenario.site.folder) / "site.yaml")
    if sc_text is None:
        sc_text = f"# scenario built in code, not read from a file ({scenario.path})\n# {scenario!r}\n"
    if site_text is None:
        site_text = f"# site built in code, not read from a file\n# {scenario.site!r}\n"
    return sc_text, site_text


def elevation_details(scenario: ScenarioSpec, used: list[str]) -> str:
    """One line per elevation source in use: name, type, datum, surface kind and path."""
    by_name = {s.name: s for s in scenario.site.elevation_sources}
    lines = []
    for i, n in enumerate(used):
        s = by_name[n]
        lines.append(f"{i}: {s.name}, type {s.type}, vertical datum {s.vertical_datum}, {s.surface}"
                     + (f", path {s.path}" if s.path is not None else ""))
    return "\n".join(lines)


def common_attrs(scenario: ScenarioSpec, schema: str, sources_used: list[str], created: _dt.datetime) -> dict:
    """The attributes docs/INTERFACES.md section 7 asks of every volume and section."""
    sc_text, site_text = scenario_texts(scenario)
    ref = scenario.site.reference
    return {
        "Conventions": "CF-1.8",
        "uavrt_sim_schema": schema,
        "title": f"uavrt_sim {schema.split('/')[0].replace('_', ' ')} for scenario {scenario.name}",
        "source": "uavrt_sim.models.link.Link.received_power, evaluated point by point (uavrt_sim.maps)",
        "scenario_name": scenario.name,
        "scenario_path": str(scenario.path),
        "scenario_yaml": sc_text,
        "site_yaml": site_text,
        "code_version": code_version(),
        "created_utc": created.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elevation_order": ",".join(elevation_order(scenario)),
        # elevation_source_index indexes this comma-separated list (0 is the first).
        "elevation_sources": ",".join(sources_used),
        "elevation_source_details": elevation_details(scenario, sources_used),
        "noise_floor_dbm_per_hz": float(scenario.receiver.noise_floor_dbm_per_hz),
        "reference_lat_deg": float(ref.lat_deg),
        "reference_lon_deg": float(ref.lon_deg),
        "attitude": "level, heading north",
        "attitude_roll_deg": LEVEL_NORTH.roll_deg,
        "attitude_pitch_deg": LEVEL_NORTH.pitch_deg,
        "attitude_yaw_deg": LEVEL_NORTH.yaw_deg,
        "antenna_height_below_drone_m": float(scenario.receiver.antenna.height_below_drone_m),
        "height_note": "height_agl_m is the drone antenna's height above the ground below it; the drone "
        "itself is antenna_height_below_drone_m higher",
        "minus_inf_note": "-inf dBm marks an exact null of the ideal antenna pattern (straight below a "
        "hanging dipole) or exact cancellation in the two-ray model; show it blank "
        "(docs/INTERFACES.md section 6, rule 8)",
        "nan_note": "NaN marks a point the link model could not evaluate (no elevation data) or did not "
        "compute (outside the tag's square)",
    }
