"""The page's JavaScript column interpolation against the Python one (uavrt_sim/viz/core.py).

Runs viewer.js's pure functions under node. Skipped where node is not installed.
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from uavrt_sim.viz import core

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
