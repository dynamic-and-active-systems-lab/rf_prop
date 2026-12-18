"""Shared pieces of study rp2-1: the pulses, the link model at every pulse, offsets, residuals, the
statistics every step uses, and the block bootstrap.

Words (the report defines them for a reader):
- residual: measured density minus (predicted power plus the group's offset), dB. The offset is the
  median of measured minus predicted over the group's heard pulses with the drone at least 6 m above
  take-off (uavrt_sim's compare.fit_offset_db, as w4-1 uses it). A group is one dataset, kind of flight
  and tag (w4-1's Context): the three surveys pooled per tag, the range line per tag, and so on.
- predicted SNR (psnr): predicted power plus the group's offset minus the median noise density of the
  tag's heard pulses in that flight (w4-1's definition, fit_fading.Context.psnr).
- deep fade: a heard pulse whose residual is below -10 dB (w4-1's below10; the offset puts each group's
  median residual at 0).
- slope: ordinary least squares of measured level (measured density minus the flight's median noise)
  on predicted SNR, within each group (each group's own means removed, the slope pooled), over heard
  pulses at predicted SNR of at least 8 dB (w4-2's calibration line, bench_field.CAL_MIN_PSNR_DB).

Nothing here changes rf_prop or uavrt_sim. uavrt_sim's modules are imported read-only, as its own
validation scripts import them.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import logging
import math
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]                                    # rf_prop
CACHE = HERE / "cache"
UAVRT_SIM = Path(os.environ.get("UAVRT_SIM", Path.home() / "Developer" / "uavrt_sim"))
FADING_FIT = UAVRT_SIM / "validation" / "cumbria" / "fading_fit"
DETECTION = UAVRT_SIM / "validation" / "detection"
PREDICTIONS = FADING_FIT / "predictions.csv.gz"
for p in (UAVRT_SIM, UAVRT_SIM / "validation" / "cumbria" / "comparison", FADING_FIT, DETECTION):
    if str(p) not in sys.path:
        sys.path.append(str(p))

log = logging.getLogger("rp2_1")

MIN_ABOVE_TAKEOFF_M = 6.0          # w4-1's selection (compare.MIN_ABOVE_TAKEOFF_FOR_FIT_M)
DEEP_DB = -10.0                    # w4-1's below10
CAL_MIN_PSNR_DB = 8.0              # w4-2's calibration line
DETECT_LEVEL_DB = 17.9             # w4-1's detection level (98% heard), for comparing with w4-1's held-out table
BLEND_START_M, BLEND_END_M = 250.0, 500.0   # the scenarios' blend (rf_prop's defaults)

# w4-1's fitted fading (fading.yaml) and per-pulse noise (item 4a).
K_DB, SIGMA_DB, DC_M, SIGMA_N_DB = 0.0, 3.6, 80.0, 1.70
N_SEEDS = 100
SEEDS = tuple(range(1, N_SEEDS + 1))
NOISE_SEED = 20261216              # w4-1's NOISE_SEED

# Block bootstrap as w4-1 (fit_fading.blocks): blocks of consecutive pulses of one tag in one flight,
# each spanning at least this much flown path (three of w4-1's 80 m correlation distances).
BLOCK_M = 240.0
N_BOOT = 200
BOOT_SEED = 20261218

# Groups: (dataset, kind, tag) -> a short name. The primary sets are the surveys and the range line;
# the held-out sets are the collar and the two Ponui kiwi; the long-range flight only where said.
GROUP_NAME = {
    ("cumbria", "survey", "A"): "survey A", ("cumbria", "survey", "B"): "survey B",
    ("cumbria", "range_line", "A"): "range line A", ("cumbria", "range_line", "B"): "range line B",
    ("cumbria", "long_range", "A"): "long-range A", ("cumbria", "long_range", "B"): "long-range B",
    ("collar", "search", "hazel"): "collar", ("ponui", "search", "ch19"): "Ponui CH19",
    ("ponui", "search", "mauri"): "Ponui Mauri",
}
PRIMARY = ("survey A", "survey B", "range line A", "range line B")
SURVEYS = ("survey A", "survey B")
RANGE_LINE = ("range line A", "range line B")
HELD_OUT = ("collar", "Ponui CH19", "Ponui Mauri")
CUMBRIA_HELD_OUT = ("collar",)
PONUI = ("Ponui CH19", "Ponui Mauri")
# Pooled sets reported throughout.
POOLS = {"primary": PRIMARY, "surveys": SURVEYS, "range line": RANGE_LINE, "collar": ("collar",),
         "Ponui": PONUI}


# --- the pulses ------------------------------------------------------------------------------------


def uavrt_sim_commit() -> str:
    import subprocess
    return subprocess.run(["git", "-C", str(UAVRT_SIM), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def load_pulses() -> pd.DataFrame:
    """w4-1's predictions.csv.gz (every heard and missed pulse) with the study's derived columns."""
    P = pd.read_csv(PREDICTIONS)
    P["group"] = [GROUP_NAME[(d, k, t)] for d, k, t in zip(P.dataset, P.kind, P.tag)]
    P["heard"] = P.heard.astype(bool)
    P["fitted"] = P.above_takeoff_m >= MIN_ABOVE_TAKEOFF_M
    # Median noise density of the tag's heard pulses in each flight (w4-1's Context.noise_med).
    nz = P[P.heard].groupby(["flight_id", "tag"]).noise_dbm_per_hz.median()
    P["noise_med_dbm_per_hz"] = [nz[(f, t)] for f, t in zip(P.flight_id, P.tag)]
    P["row"] = np.arange(len(P))
    return P


def scenarios() -> dict:
    """w4-1's median-model scenario per dataset (fading_data.scenario_for: no clutter on the path, no cover)."""
    import fading_data as fd
    return {key: fd.scenario_for(key, path) for key, _, path, _ in fd.DATASETS}


def site_enu(P: pd.DataFrame, scs: dict) -> tuple[np.ndarray, np.ndarray]:
    from rf_prop import geometry
    from rf_prop.types import GeoPoint
    east, north = np.full(len(P), np.nan), np.full(len(P), np.nan)
    for key, sc in scs.items():
        s = (P.dataset == key).to_numpy()
        ref = sc.site.reference
        e, n, _ = geometry.geodetic_to_enu(P.lat_deg.to_numpy()[s], P.lon_deg.to_numpy()[s], np.zeros(s.sum()),
                                           GeoPoint(ref.lat_deg, ref.lon_deg, 0.0))
        east[s], north[s] = e, n
    return east, north


# --- the link model at every pulse ------------------------------------------------------------------

LINK_FIELDS = ("near_loss_db", "far_loss_db", "ground_distance_m", "slant_range_m", "elevation_at_rx_deg",
               "azimuth_rx_to_tx_deg", "tx_ground_amsl_m", "rx_height_above_tx_ground_m", "rx_gain_direct_dbi")


def _hash(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else repr(p).encode())
        h.update(b"\0")
    return h.hexdigest()[:16]


def link_at_pulses(P: pd.DataFrame, scs: dict, pattern: str | None = None, label: str = "ideal") -> dict[str, np.ndarray]:
    """rf_prop's batched link (Link.received_power_batch) at every pulse, with the receiving antenna's
    pattern replaced by `pattern` (a name or a CSV path; None keeps the scenario's half-wave dipole).

    The link is run with the blend from 0 to 1 m, so the far model (ITU-R P.1812) is evaluated at
    every pulse where it can be and the near model (two-ray) everywhere; the default blend (250 to
    500 m) is then recomposed exactly as link.py does it (blend_mix). Neither model depends on the
    blend settings, and run() checks the recomposition against w4-1's predictions.

    Results are cached in cache/ under a hash of rf_prop's version, the scenarios, the pattern file's
    bytes and the pulses' positions and attitudes. Each tag is one call: one transmitter position
    against all its pulses, so the call's `workers` (which split transmitter positions) would not
    divide the work, and it is left at None.
    """
    import rf_prop
    from rf_prop import link
    from rf_prop.types import Attitude

    pbytes = Path(pattern).read_bytes() if pattern and Path(pattern).exists() else (pattern or "").encode()
    cols = ["dataset", "tag", "lat_deg", "lon_deg", "amsl_m", "roll_deg", "pitch_deg", "yaw_deg"]
    key = _hash(rf_prop.__version__, sorted((k, repr(v)) for k, v in scs.items()), pbytes,
                P[cols].to_csv(index=False).encode())
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"link_{label}_{key}.npz"
    if path.exists():
        with np.load(path) as z:
            return {k: z[k] for k in LINK_FIELDS}
    out = {k: np.full(len(P), np.nan) for k in LINK_FIELDS}
    for dkey, sc0 in scs.items():
        sc = replace(sc0, propagation=replace(sc0.propagation, blend_start_m=0.0, blend_end_m=1.0))
        if pattern is not None:
            sc = replace(sc, receiver=replace(sc.receiver, antenna=replace(sc.receiver.antenna, pattern=str(pattern))))
        with link.Link(sc) as lk:
            for t in sc.transmitters:
                s = ((P.dataset == dkey) & (P.tag == t.id)).to_numpy()
                d = P[s]
                att = [Attitude(r, p, y) for r, p, y in zip(d.roll_deg, d.pitch_deg, d.yaw_deg)]
                br = lk.received_power_batch(t, np.array([t.position.lat_deg]), np.array([t.position.lon_deg]),
                                             d.lat_deg.to_numpy(), d.lon_deg.to_numpy(), d.amsl_m.to_numpy(), att)
                for k in LINK_FIELDS:
                    out[k][s] = getattr(br, k)[0]
    np.savez_compressed(path, **out)
    return out


def blend_mix(L: dict, start_m: float = BLEND_START_M, end_m: float = BLEND_END_M, which: str = "blend") -> np.ndarray:
    """Predicted power, dBm (EIRP 0, no cover, cable or polarization loss, as in w4-1's scenarios):
    'blend' as link.py (the far model replaces the near one where it could not be evaluated),
    'near' the two-ray model alone, 'far' P.1812 alone (NaN where it could not be evaluated)."""
    from rf_prop import blend
    near, far = L["near_loss_db"], L["far_loss_db"]
    if which == "near":
        return -near
    if which == "far":
        return -far
    w = np.asarray(blend.blend_weight(L["ground_distance_m"], start_m, end_m), float)
    w = np.where(np.isnan(far), 0.0, w)
    loss = np.where(w <= 0.0, near, np.where(w >= 1.0, far, (1.0 - w) * near + w * np.nan_to_num(far)))
    return -loss


# --- offsets, residuals, statistics -----------------------------------------------------------------


class Model:
    """One model variant's prediction at every pulse, with its offsets, residuals and predicted SNR."""

    def __init__(self, P: pd.DataFrame, power_dbm: np.ndarray, name: str = ""):
        self.P, self.name = P, name
        self.power = np.asarray(power_dbm, float)
        self.delta = P.measured_dbm_per_hz.to_numpy() - self.power
        g = P.group.to_numpy()
        fit_heard = (P.heard & P.fitted).to_numpy() & np.isfinite(self.delta)
        self.offset = {k: float(np.median(self.delta[fit_heard & (g == k)])) for k in sorted(set(g))
                       if (fit_heard & (g == k)).any()}
        off = np.array([self.offset.get(k, np.nan) for k in g])
        self.resid = self.delta - off
        self.psnr = self.power + off - P.noise_med_dbm_per_hz.to_numpy()
        self.meas_rel = P.measured_dbm_per_hz.to_numpy() - P.noise_med_dbm_per_hz.to_numpy()


def mask(P: pd.DataFrame, groups, heard: bool | None = True) -> np.ndarray:
    m = (P.fitted & P.group.isin(groups)).to_numpy().copy()
    if heard is True:
        m = m & P.heard.to_numpy()
    return m


def robust_sd(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return 1.4826 * float(np.median(np.abs(x - np.median(x)))) if x.size else math.nan


def mad(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(np.abs(x - np.median(x)))) if x.size else math.nan


def within_slope(x, y, g, w=None) -> float:
    """Pooled within-group OLS slope of y on x (each group's own weighted means removed)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones_like(x) if w is None else np.asarray(w, float)
    sxy = sxx = 0.0
    for k in set(g):
        m = (g == k) & (w > 0)
        if m.sum() < 3:
            continue
        ww = w[m]
        xm, ym = np.average(x[m], weights=ww), np.average(y[m], weights=ww)
        sxy += float(np.sum(ww * (x[m] - xm) * (y[m] - ym)))
        sxx += float(np.sum(ww * (x[m] - xm) ** 2))
    return sxy / sxx if sxx > 0 else math.nan


def slope(M: Model, m: np.ndarray, w=None) -> float:
    """w4-2's slope of measured level on predicted SNR, within groups, heard pulses at psnr >= 8 dB."""
    s = m & (M.psnr >= CAL_MIN_PSNR_DB) & np.isfinite(M.psnr) & np.isfinite(M.meas_rel)
    return within_slope(M.psnr[s], M.meas_rel[s], M.P.group.to_numpy()[s], None if w is None else w[s])


def wquantile(x, q, w=None):
    """Quantile(s) of x with integer weights (inverted CDF, as repeating each value w times)."""
    x = np.asarray(x, float)
    if w is None:
        return np.percentile(x, q)
    w = np.asarray(w, float)
    o = np.argsort(x, kind="stable")
    x, w = x[o], w[o]
    c = np.cumsum(w)
    tot = c[-1]
    qs = np.atleast_1d(np.asarray(q, float)) / 100.0
    out = []
    for qq in qs:
        # linear interpolation between order statistics, as numpy's default on the repeated values
        pos = qq * (tot - 1)
        lo, hi = math.floor(pos), math.ceil(pos)
        xl = x[np.searchsorted(c, lo + 1)]
        xh = x[np.searchsorted(c, hi + 1)]
        out.append(xl + (pos - lo) * (xh - xl))
    return np.array(out) if np.ndim(q) else out[0]


def stats(M: Model, m: np.ndarray, w=None) -> dict:
    """The residual's summary over heard pulses in m (w: bootstrap weights)."""
    r = M.resid[m]
    ww = None if w is None else w[m]
    if r.size == 0 or (ww is not None and ww.sum() == 0):
        return {"n": 0}
    med = float(wquantile(r, 50, ww))
    p10, p90 = (float(v) for v in wquantile(r, [10, 90], ww))
    dev = np.abs(r - med)
    out = {"n": int(r.size if ww is None else ww.sum()), "median_db": med, "mad_db": float(wquantile(dev, 50, ww)),
           "p10_p90_db": p90 - p10,
           "deep_share": float(np.average(r < DEEP_DB, weights=ww))}
    return out


# --- block bootstrap --------------------------------------------------------------------------------


def blocks(P: pd.DataFrame, east: np.ndarray, north: np.ndarray, m: np.ndarray) -> list[list[np.ndarray]]:
    """w4-1's blocks (fit_fading.blocks) over the pulses in m, heard and missed alike: per tag and flight,
    consecutive pulses in time order, each block closed once it spans BLOCK_M of flown path; a short
    last block joins the one before."""
    out = []
    keys = P.loc[m, ["tag", "flight_id"]].drop_duplicates().sort_values(["tag", "flight_id"]).itertuples(index=False)
    t_all, tag, fl = P.utc_unix_s.to_numpy(), P.tag.to_numpy(), P.flight_id.to_numpy()
    for t, f in keys:
        idx = np.flatnonzero(m & (tag == t) & (fl == f))
        idx = idx[np.argsort(t_all[idx], kind="stable")]
        step = np.r_[0.0, np.hypot(np.diff(east[idx]), np.diff(north[idx]))]
        cur, path, bl = [], 0.0, []
        for j, st in zip(idx, step):
            if cur:
                path += st
            cur.append(j)
            if path >= BLOCK_M:
                bl.append(np.array(cur))
                cur, path = [], 0.0
        if cur:
            if bl:
                bl[-1] = np.r_[bl[-1], cur]
            else:
                bl.append(np.array(cur))
        out.append(bl)
    return out


def boot_weights(n: int, bl: list[list[np.ndarray]], n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    """Yields N_BOOT weight vectors (pulse i taken w_i times), blocks resampled within each tag and flight."""
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        w = np.zeros(n)
        for b in bl:
            for j in rng.integers(0, len(b), len(b)):
                w[b[j]] += 1
        yield w


def refit(P: pd.DataFrame, power: np.ndarray, w: np.ndarray, name: str = "") -> Model:
    """A Model whose offsets are the weighted medians over the resample (each group refitted)."""
    M = Model(P, power, name)
    g = P.group.to_numpy()
    fit_heard = (P.heard & P.fitted).to_numpy() & np.isfinite(M.delta) & (w > 0)
    for k in list(M.offset):
        s = fit_heard & (g == k)
        if s.any():
            M.offset[k] = float(wquantile(M.delta[s], 50, w[s]))
    off = np.array([M.offset.get(k, np.nan) for k in g])
    M.resid = M.delta - off
    M.psnr = M.power + off - P.noise_med_dbm_per_hz.to_numpy()
    return M


def ci(values, lo=2.5, hi=97.5) -> tuple[float, float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, lo)), float(np.percentile(v, hi))) if v.size else (math.nan, math.nan)


# --- output ----------------------------------------------------------------------------------------


def fmt(v, digits: int = 4) -> str:
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "true" if v else "false"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "" if np.isnan(v) else ("inf" if v > 0 else "-inf")
        s = f"{float(v):.{digits}f}"
        return "0." + "0" * digits if s == "-0." + "0" * digits else s
    return str(v)


def write_table(path: Path, rows: list[dict], digits: int = 4) -> None:
    """CSV with fixed decimals, so a rerun gives the same bytes."""
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    buf = io.StringIO()
    buf.write(",".join(cols) + "\n")
    for r in rows:
        cells = []
        for k in cols:
            s = fmt(r.get(k), digits)
            cells.append(f'"{s}"' if ("," in s or '"' in s) else s)
        buf.write(",".join(cells) + "\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(buf.getvalue())
