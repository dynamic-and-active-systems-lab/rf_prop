"""The page's JavaScript column interpolation against the Python one (uavrt_sim/viz/core.py).

Runs viewer.js's pure functions under node. Skipped where node is not installed.
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from rf_prop.viz import core

JS = Path(core.__file__).with_name("viewer.js")
NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_js_column_interp_matches_python():
    rng = np.random.default_rng(3)
    cases = []
    for _ in range(200):
        h = np.sort(rng.choice(np.arange(5, 200), size=rng.integers(1, 9), replace=False)).astype(float)
        g = rng.uniform(-10, 400)
        levels = g + h
        values = rng.uniform(-140, -60, size=h.size)
        z = rng.uniform(levels[0] - 30, levels[-1] + 30, size=7).tolist() + [levels[0], levels[-1]]
        cases.append({"zl": levels.tolist(), "vl": values.tolist(), "z": z})
    script = f"""
const v = require({json.dumps(str(JS))});
const cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));
console.log(JSON.stringify(cases.map(c => c.z.map(z => {{ const r = v.columnInterp(c.zl, c.vl, z); return Number.isNaN(r) ? null : r; }}))));
"""
    out = subprocess.run([NODE, "-e", script], input=json.dumps(cases), capture_output=True, text=True, check=True)
    js = json.loads(out.stdout)
    n_inside = 0
    for c, got in zip(cases, js):
        want = [core.column_interp(np.array(c["zl"]), np.array(c["vl"]), z) for z in c["z"]]
        for w, g in zip(want, got):
            if np.isnan(w):
                assert g is None
            else:
                n_inside += 1
                assert g == pytest.approx(float(w), abs=1e-9)
    assert n_inside > 400


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_js_column_interp_matches_python_with_nan_levels():
    """Altitude files have NaN at levels below the ground; both sides must blank the same brackets."""
    rng = np.random.default_rng(7)
    cases = []
    for _ in range(200):
        levels = np.sort(rng.choice(np.arange(100, 400), size=int(rng.integers(2, 8)), replace=False)).astype(float)
        values = rng.uniform(-140, -60, size=levels.size)
        values[: int(rng.integers(0, levels.size))] = np.nan  # the lowest levels under the ground
        z = rng.uniform(levels[0] - 20, levels[-1] + 20, size=9).tolist()
        cases.append({"zl": levels.tolist(), "vl": [None if np.isnan(v) else v for v in values], "z": z})
    script = f"""
const v = require({json.dumps(str(JS))});
const cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));
console.log(JSON.stringify(cases.map(c => c.z.map(z => {{ const r = v.columnInterp(c.zl, c.vl.map(x => x === null ? NaN : x), z); return Number.isNaN(r) ? null : r; }}))));
"""
    out = subprocess.run([NODE, "-e", script], input=json.dumps(cases), capture_output=True, text=True, check=True)
    n_inside = n_blank = 0
    for c, got in zip(cases, json.loads(out.stdout)):
        vl = np.array([np.nan if v is None else v for v in c["vl"]])
        for z, g in zip(c["z"], got):
            w = core.column_interp(np.array(c["zl"]), vl, z)
            if np.isnan(w):
                n_blank += 1
                assert g is None
            else:
                n_inside += 1
                assert g == pytest.approx(float(w), abs=1e-9)
    assert n_inside > 200 and n_blank > 200
