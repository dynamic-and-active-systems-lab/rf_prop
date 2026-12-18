"""w4-2's field comparison (uavrt_sim validation/detection/bench_field.field), called read-only with
this study's predictions in place of w4-1's.

field() needs w4-1's Context (built here from a predictions file of the same columns, with the
variant's power_dbm) and w4-2's detection results, which are rebuilt from the tables w4-2 wrote
(curve.csv, reported.csv, grouping/found_by_level_and_mode.csv and the segment step in
grouping/model_vs_mixed_summary.csv) and the extra per-pulse scatter from comparison/hover_scatter.csv.
Those tables carry four decimals, so the result can differ from w4-2's own in the last digits; run()
in step 2 reproduces w4-2's numbers with w4-1's predictions as a check.
"""

from __future__ import annotations

import gzip
import io

import numpy as np
import pandas as pd

import common as C

UD = C.DETECTION / "uavrt_detection"


def _res() -> tuple[dict, float]:
    res = {"curves": {}, "reported": {}}
    for s in ("cumbria_tag_a", "cumbria_tag_b"):
        res["curves"][("uavrt_detection", s)] = pd.read_csv(UD / s / "curve.csv")
        res["reported"][("uavrt_detection", s)] = pd.read_csv(UD / s / "reported.csv")
    F = pd.read_csv(UD / "grouping" / "found_by_level_and_mode.csv")
    step = float(pd.read_csv(UD / "grouping" / "model_vs_mixed_summary.csv").step_pulses.iloc[0])
    res["grouping"] = {"uavrt": {"F": F, "step_pulses": step}}
    hv = pd.read_csv(UD / "comparison" / "hover_scatter.csv")
    extra = float(hv.value.iloc[-1])
    return res, extra


def write_predictions(P: pd.DataFrame, power_dbm: np.ndarray, path) -> None:
    import fading_data as fd
    Q = pd.read_csv(C.PREDICTIONS)
    Q["power_dbm"] = np.asarray(power_dbm, float)
    buf = io.StringIO()
    Q[list(fd.COLUMNS)].to_csv(buf, index=False, lineterminator="\n", float_format=lambda v: repr(float(v)), na_rep="nan")
    with open(path, "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0, filename="") as g:
        g.write(buf.getvalue().encode())


def expected_missed(P: pd.DataFrame, power_dbm: np.ndarray, label: str) -> dict:
    """Pooled totals of w4-2's field comparison with these predictions: pulses, heard, missed, and the
    misses expected by the per-pulse curve, the group model and the calibrated-line comparison."""
    import bench_field
    import fading_stats as fst
    import fit_fading as ff
    C.CACHE.mkdir(exist_ok=True)
    path = C.CACHE / f"predictions_{label}.csv.gz"
    write_predictions(P, power_dbm, path)
    ctx = ff.Context(path)
    res, extra = _res()
    tab, totals, noise, fit, lines = bench_field.field(None, res, ctx, ff, fst, extra)
    pooled = totals[totals.group == "pooled"].iloc[0]
    out = {"variant": label, "pulses": int(pooled.pulses), "heard": int(pooled.heard), "missed": int(pooled.missed),
           "expected_missed_per_pulse": float(pooled.missed_per_pulse_model),
           "expected_missed_group_model": float(pooled.missed_group_model),
           "expected_missed_calibrated": float(pooled.missed_calibrated_model),
           "offset_fit_db": float(fit["offset_db"])}
    for _, r in totals.iterrows():
        if r.group != "pooled":
            out[f"expected_missed_per_pulse {r.group}"] = float(r.missed_per_pulse_model)
            out[f"missed {r.group}"] = int(r.missed)
    return out
