"""Step 1: where the misfit is, and the distance trend (cause g, the coordinator's addendum).

Tables:
- where.csv: per group and pooled set, for heard pulses the median residual, MAD, deep-fade count
  and share, the slope (common.slope) and the share of all deep fades of the set that fall in the bin
  against the share of heard pulses there (enrichment); for all pulses (heard and missed) the share
  heard; against elevation, ground distance, height above the tag's ground, azimuth from the tag and
  predicted SNR.
- distance_legs.csv: the residual against ground distance per flight and per leg (legs.py), for the
  default blend, the two-ray (near) model alone and P.1812 (far) alone, each with its own offsets;
  with the leg's course, its azimuth from the tag and whether it approaches or leaves the tag.
- distance_slopes.csv: the residual's least-squares slope against log10 of ground distance, dB per
  decade, per group, flight and leg, for the three models; and beyond 250 m only.
"""

from __future__ import annotations

import math

import numpy as np

import common as C

ELEV_EDGES = (0.0, 30.0, 60.0, 75.0, 85.0, 90.0001)
DIST_EDGES = (0.0, 25.0, 50.0, 100.0, 200.0, 300.0, 400.0, 500.0, 700.0, 1000.0, 1500.0, 2500.0)
HEIGHT_EDGES = (0.0, 40.0, 60.0, 80.0, 100.0, 120.0, 140.0, 300.0)
AZ_EDGES = tuple(-22.5 + 45.0 * k for k in range(9))           # 8 sectors centered on N, NE, ...
AZ_NAMES = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
PSNR_EDGES = (-math.inf, 0.0, 6.0, 12.0, 18.0, 24.0, 30.0, 40.0, math.inf)
DIST_GROUPS = C.PRIMARY + ("long-range B",) + C.HELD_OUT


def bin_rows(S, M, var: str, x: np.ndarray, edges, names=None, groups=None) -> list[dict]:
    P = S.P
    rows = []
    sets = [(g, (g,)) for g in (groups or C.PRIMARY + C.HELD_OUT)] + [(k, v) for k, v in C.POOLS.items()]
    for name, grp in sets:
        heard = C.mask(P, grp)
        allp = C.mask(P, grp, heard=None)
        deep_all = heard & (M.resid < C.DEEP_DB)
        n_deep, n_heard = int(deep_all.sum()), int(heard.sum())
        for k in range(len(edges) - 1):
            lo, hi = edges[k], edges[k + 1]
            inb = (x >= lo) & (x < hi)
            h = heard & inb
            a = allp & inb
            if a.sum() == 0:
                continue
            st = C.stats(M, h) if h.any() else {"n": 0}
            nd = int((h & (M.resid < C.DEEP_DB)).sum())
            rows.append({"variable": var, "bin": names[k] if names else f"{lo:g} to {hi:g}", "bin_lo": lo, "bin_hi": hi,
                         "set": name, "heard": int(h.sum()), "expected": int(a.sum()),
                         "share_heard": float(h.sum() / a.sum()),
                         "median_db": st.get("median_db"), "mad_db": st.get("mad_db"),
                         "deep_fades": nd, "deep_share": st.get("deep_share"),
                         "share_of_set_deep_fades": nd / n_deep if n_deep else math.nan,
                         "share_of_set_heard": h.sum() / n_heard if n_heard else math.nan,
                         "slope": C.slope(M, h) if h.sum() >= 10 else math.nan})
    return rows


def where(S) -> list[dict]:
    M = S.M0
    rows = []
    rows += bin_rows(S, M, "elevation_deg", S.depression, ELEV_EDGES)
    rows += bin_rows(S, M, "ground_distance_m", S.d, DIST_EDGES)
    rows += bin_rows(S, M, "height_above_tag_ground_m", S.h_tag, HEIGHT_EDGES)
    az = (S.az_from_tag + 22.5) % 360.0 - 22.5
    rows += bin_rows(S, M, "azimuth_from_tag_deg", az, AZ_EDGES, AZ_NAMES)
    rows += bin_rows(S, M, "predicted_snr_db", M.psnr, PSNR_EDGES)
    return rows


def _log_slope(x, r) -> float:
    ok = np.isfinite(x) & np.isfinite(r) & (x > 0)
    if ok.sum() < 8 or np.ptp(np.log10(x[ok])) < 0.05:
        return math.nan
    return float(np.polyfit(np.log10(x[ok]), r[ok], 1)[0])


def _units(S):
    """(group, flight, leg) units: the whole group, each flight, each leg."""
    P = S.P
    out = []
    for g in DIST_GROUPS:
        gm = C.mask(P, (g,))
        out.append((g, "all", "all", gm))
        for f in sorted(set(P.flight_id[gm])):
            fm = gm & (P.flight_id == f).to_numpy()
            out.append((g, f, "all", fm))
            for lg in sorted(set(P.leg[fm]) - {""}):
                out.append((g, f, lg.split("#")[1], fm & (P.leg == lg).to_numpy()))
    return out


def distance_tables(S) -> tuple[list[dict], list[dict]]:
    P = S.P
    models = {"blend": S.M0, "near": S.M_near, "far": S.M_far}
    legs_rows, slope_rows = [], []
    t = P.utc_unix_s.to_numpy()
    for g, f, lg, m in _units(S):
        if m.sum() < 5:
            continue
        course = float(np.nanmedian(P.leg_course_deg.to_numpy()[m])) if lg != "all" else math.nan
        az = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(S.az_from_tag[m]))))) % 360.0)
        trend = ""
        if lg != "all":
            idx = np.flatnonzero(m)
            idx = idx[np.argsort(t[idx])]
            dd = np.polyfit(t[idx] - t[idx[0]], S.d[idx], 1)[0] if idx.size > 2 else 0.0
            trend = "leaving" if dd > 0 else "approaching"
        base = {"group": g, "flight_id": f, "leg": lg, "leg_course_deg": course, "azimuth_from_tag_deg": az,
                "direction": trend, "heard": int(m.sum()), "height_above_takeoff_m": float(np.median(P.above_takeoff_m[m])),
                "distance_min_m": float(S.d[m].min()), "distance_max_m": float(S.d[m].max())}
        row = dict(base)
        for name, M in models.items():
            row[f"slope_{name}_db_per_decade"] = _log_slope(S.d[m], M.resid[m])
            far = m & (S.d >= C.BLEND_START_M)
            row[f"slope_{name}_beyond_250m_db_per_decade"] = _log_slope(S.d[far], M.resid[far]) if far.sum() >= 8 else math.nan
        slope_rows.append(row)
        for k in range(len(DIST_EDGES) - 1):
            b = m & (S.d >= DIST_EDGES[k]) & (S.d < DIST_EDGES[k + 1])
            if b.sum() < 3:
                continue
            r = {**base, "distance_lo_m": DIST_EDGES[k], "distance_hi_m": DIST_EDGES[k + 1], "pulses": int(b.sum())}
            for name, M in models.items():
                v = M.resid[b]
                v = v[np.isfinite(v)]
                r[f"median_{name}_db"] = float(np.median(v)) if v.size else math.nan
            r["far_minus_near_loss_median_db"] = float(np.nanmedian(S.L0["far_loss_db"][b] - S.L0["near_loss_db"][b]))
            r["blend_weight_median"] = float(np.median(S.w_blend[b]))
            legs_rows.append(r)
    return legs_rows, slope_rows


def run(S, out, R=None) -> dict:
    rows = where(S)
    C.write_table(out / "where.csv", rows)
    legs_rows, slope_rows = distance_tables(S)
    C.write_table(out / "distance_legs.csv", legs_rows)
    C.write_table(out / "distance_slopes.csv", slope_rows)
    return {"where": rows, "distance_legs": legs_rows, "distance_slopes": slope_rows}
