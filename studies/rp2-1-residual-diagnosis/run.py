"""Study rp2-1: rank the causes of the median link model's misfit to the field data.

Run from the rf_prop repository root, in an environment with rf_prop installed (pip install -e .) and
this study's requirements.txt:

    python studies/rp2-1-residual-diagnosis/run.py            # every table into tables/, figures into
                                                              # docs/reports/rp2-1-residual-diagnosis/
    python studies/rp2-1-residual-diagnosis/run.py --check    # re-create every table in a temporary
                                                              # folder and compare byte for byte

Reads uavrt_sim's files where they are (~/Developer/uavrt_sim, or $UAVRT_SIM), the lidar in the shared
data folder, and for step 3 the PX4 flight logs ($UAVRT_FLIGHT_DATA, as uavrt_sim's
validation/cumbria/scripts/config.py). Link results and the PX4 extracts are cached in cache/ (ignored
by git); delete it to recompute them. README.md defines every output.
"""

from __future__ import annotations

import argparse
import filecmp
import logging
import math
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402

TABLES = HERE / "tables"
FIGURES = C.REPO / "docs" / "reports" / "rp2-1-residual-diagnosis"
PATTERNS = HERE / "patterns"
log = logging.getLogger("rp2_1")


class Study:
    """Everything the steps share: the pulses with their labels and geometry, the link at every pulse
    for the ideal dipole, and the baseline model (w4-1's) with its two parts alone."""

    def __init__(self):
        import legs
        self.P = P = C.load_pulses()
        self.scs = C.scenarios()
        self.east, self.north = C.site_enu(P, self.scs)
        lab = legs.label_pulses(P)
        for k in lab.columns:
            P[k] = lab[k].to_numpy()
        self.L0 = C.link_at_pulses(P, self.scs, None, "ideal")
        self.power0 = C.blend_mix(self.L0)
        self.M0 = C.Model(P, self.power0, "ideal dipole, default blend")
        self.M_near = C.Model(P, C.blend_mix(self.L0, which="near"), "two-ray alone")
        self.M_far = C.Model(P, C.blend_mix(self.L0, which="far"), "P.1812 alone")
        from rf_prop import blend
        self.w_blend = np.asarray(blend.blend_weight(self.L0["ground_distance_m"], C.BLEND_START_M, C.BLEND_END_M), float)
        self.d = self.L0["ground_distance_m"]
        self.depression = -self.L0["elevation_at_rx_deg"]          # elevation of the drone's antenna seen from the tag
        self.az_from_tag = (self.L0["azimuth_rx_to_tx_deg"] + 180.0) % 360.0
        self.h_tag = P.amsl_m.to_numpy() - self.L0["tx_ground_amsl_m"]  # the drone's height above the tag's ground
        self.reproduce = self.reproduce_rows()

    def reproduce_rows(self) -> list[dict]:
        P = self.P
        rows = []
        diff = np.abs(self.power0 - P.power_dbm.to_numpy())
        for key in sorted(set(P.dataset)):
            s = (P.dataset == key).to_numpy()
            rows.append({"dataset": key, "pulses": int(s.sum()), "heard": int((s & P.heard.to_numpy()).sum()),
                         "max_abs_difference_db": float(diff[s].max()),
                         "infinite_predictions": int(np.isinf(self.power0[s]).sum())})
        rows.append({"dataset": "all", "pulses": len(P), "heard": int(P.heard.sum()),
                     "max_abs_difference_db": float(diff.max()), "infinite_predictions": int(np.isinf(self.power0).sum())})
        return rows


def build(out: Path, figures: Path | None) -> dict:
    import patterns
    import step1, step2, step3, step4, step5, step6, step7
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    S = Study()
    R = {"uavrt_sim_commit": C.uavrt_sim_commit()}
    C.write_table(out / "reproduce.csv", S.reproduce, digits=15)
    # Every pattern of the profile goes to the cache, where the link reads it; the brief's seven are also
    # written as outputs (patterns/), so --check compares them.
    S.pattern_dir = C.CACHE / "patterns"
    for f in patterns.F_PROFILE_DB:
        patterns.write_pattern(S.pattern_dir / f"dipole_fill_{patterns.label(f)}.csv", f)
    for f in patterns.F_TABLE_DB:
        patterns.write_pattern((out / "patterns" if out != TABLES else PATTERNS) / f"dipole_fill_{patterns.label(f)}.csv", f)
    log.info("study context: %.0f s", time.time() - t0)
    for name, step in (("step1", step1), ("step2", step2), ("step3", step3), ("step4", step4), ("step5", step5),
                       ("step6", step6), ("step7", step7)):
        t1 = time.time()
        R[name] = step.run(S, out, R)
        log.info("%s: %.0f s", name, time.time() - t1)
    if figures is not None:
        import rp2_figures as fig
        fig.draw(S, R, figures)
    log.info("total: %.0f s", time.time() - t0)
    return R


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="re-create every table in a temporary folder and compare")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    if not a.check:
        build(TABLES, None if a.no_figures else FIGURES)
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp) / "tables"
        build(tmp, None)
        bad = []
        made = sorted(p.relative_to(tmp) for p in tmp.rglob("*") if p.is_file())
        for rel in made:
            ref = (PATTERNS / rel.relative_to("patterns")) if rel.parts[0] == "patterns" else TABLES / rel
            if not ref.exists():
                bad.append(f"{rel}: not in the study's folder")
            elif not filecmp.cmp(tmp / rel, ref, shallow=False):
                bad.append(f"{rel}: differs")
        kept = sorted(p.relative_to(TABLES) for p in TABLES.rglob("*") if p.is_file())
        bad += [f"{rel}: in the study's folder but not re-created" for rel in kept if rel not in made]
        print("\n".join(bad) if bad else f"check: all {len(made)} tables and pattern files re-created byte for byte")
        return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
