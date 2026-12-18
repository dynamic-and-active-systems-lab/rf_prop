"""Step 4: height near the ground (cause c).

Vertical segments (legs.py: the take-off climbs and the descents to land, the drone moving under
1.5 m/s horizontally) hold the drone over one spot while its height changes. Per segment and tag:
the residual against the drone's height above the tag's ground. Whether the change is a smooth trend
(the median model's error with height) or added scatter is told by the semivariogram of pairs of
pulses less than 5 m apart horizontally, by their height difference: a smooth trend makes it grow with
the height difference and disappears once each segment's trend is removed; added scatter does
neither. The trend removed is a least-squares quadratic in height per segment and tag (trend()); the running
median in 10 m bins is given alongside as a more flexible check (its range, trend_range_running_db).

The long-range flight's climb and descent are used for the shape only: a trend with height over one
spot does not depend on the tag's power (its mortality-mode power is unknown).

Tables: height_vertical.csv (per segment and tag), height_profile.csv (median residual against height
above the tag's ground over the vertical segments, pooled), height_semivariogram.csv,
height_deep.csv (deep-fade share by height above the tag's ground, all heard pulses).
"""

from __future__ import annotations

import math

import numpy as np

import common as C

HEIGHT_BIN_M = 10.0
DH_EDGES = (0.0, 5.0, 15.0, 30.0, 60.0, 200.0)
H_EDGES = (0.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 120.0, 140.0, 300.0)
SETS = {"surveys": C.SURVEYS, "range line": C.RANGE_LINE, "long-range B (shape only)": ("long-range B",),
        "collar": ("collar",), "Ponui": C.PONUI}


def trend(h, r):
    """The segment's trend with height: a least-squares quadratic in height (three parameters, so it
    follows a smooth change but not pulse-to-pulse scatter); a straight line under 8 pulses."""
    deg = 2 if h.size >= 8 else 1
    if np.ptp(h) < 1.0:
        return np.full_like(r, np.median(r))
    hc = (h - h.mean()) / max(np.ptp(h), 1.0)
    return np.polyval(np.polyfit(hc, r, deg), hc)


def running_trend(h, r):
    """Median residual in HEIGHT_BIN_M bins of height, linearly interpolated to each pulse."""
    edges = np.arange(math.floor(h.min() / HEIGHT_BIN_M) * HEIGHT_BIN_M, h.max() + HEIGHT_BIN_M, HEIGHT_BIN_M)
    c, v = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        s = (h >= a) & (h < b)
        if s.sum() >= 2:
            c.append(float(np.median(h[s])))
            v.append(float(np.median(r[s])))
    if len(c) < 2:
        return np.full_like(r, np.median(r))
    return np.interp(h, c, v)


def run(S, out, R) -> dict:
    P, M = S.P, S.M0
    vert = P.vert.to_numpy()
    h = S.h_tag
    seg_rows, prof_rows, sv_rows, deep_rows = [], [], [], []
    detr = np.full(len(P), np.nan)
    for name, grp in SETS.items():
        m = C.mask(P, grp) & (vert != "")
        for key in sorted(set(zip(vert[m], P.tag.to_numpy()[m]))):
            s = m & (vert == key[0]) & (P.tag.to_numpy() == key[1])
            if s.sum() < 6:
                continue
            r, hh = M.resid[s], h[s]
            tr = trend(hh, r)
            detr[s] = r - tr
            b = np.polyfit(hh, r, 1)[0] if np.ptp(hh) > 5 else math.nan
            seg_rows.append({"set": name, "segment": key[0], "tag": key[1], "heard": int(s.sum()),
                             "height_min_m": float(hh.min()), "height_max_m": float(hh.max()),
                             "median_db": float(np.median(r)), "trend_range_db": float(np.ptp(tr)),
                             "trend_range_running_db": float(np.ptp(running_trend(hh, r))),
                             "linear_slope_db_per_10m": 10 * b,
                             "residual_low20pct_heights_db": float(np.median(r[hh <= np.percentile(hh, 20)])),
                             "residual_high20pct_heights_db": float(np.median(r[hh >= np.percentile(hh, 80)])),
                             "robust_sd_db": C.robust_sd(r), "robust_sd_about_trend_db": C.robust_sd(r - tr),
                             "deep_share": float(np.mean(r < C.DEEP_DB))})
        # pooled profile against height
        for a, b2 in zip(H_EDGES[:-1], H_EDGES[1:]):
            s = m & (h >= a) & (h < b2)
            if s.sum() >= 3:
                prof_rows.append({"set": name, "height_lo_m": a, "height_hi_m": b2, "heard": int(s.sum()),
                                  "median_db": float(np.median(M.resid[s])), "robust_sd_db": C.robust_sd(M.resid[s]),
                                  "deep_share": float(np.mean(M.resid[s] < C.DEEP_DB))})
        # semivariogram of pairs under 5 m apart horizontally, by height difference: vertical-segment
        # pulses, raw and detrended; and the set's level pairs (any pulses, height difference < 5 m)
        allm = C.mask(P, grp)
        idx = np.flatnonzero(allm)
        tag, fl = P.tag.to_numpy(), P.flight_id.to_numpy()
        sums = {}
        for t in sorted(set(tag[idx])):
            for f in sorted(set(fl[idx])):
                g = idx[(tag[idx] == t) & (fl[idx] == f)]
                if g.size < 2:
                    continue
                ii, jj = np.triu_indices(g.size, 1)
                a_, b_ = g[ii], g[jj]
                dxy = np.hypot(S.east[a_] - S.east[b_], S.north[a_] - S.north[b_])
                dh = np.abs(P.above_takeoff_m.to_numpy()[a_] - P.above_takeoff_m.to_numpy()[b_])
                keep = dxy < 5.0
                a_, b_, dh = a_[keep], b_[keep], dh[keep]
                both_vert = (vert[a_] != "") & (vert[a_] == vert[b_])
                for k in range(len(DH_EDGES) - 1):
                    sel = (dh >= DH_EDGES[k]) & (dh < DH_EDGES[k + 1])
                    for kind, ss, x in (("all pairs, raw", sel, M.resid), ("same vertical segment, raw", sel & both_vert, M.resid),
                                        ("same vertical segment, trend removed", sel & both_vert, detr)):
                        d2 = (x[a_[ss]] - x[b_[ss]]) ** 2
                        d2 = d2[np.isfinite(d2)]
                        acc = sums.setdefault((kind, k), [0.0, 0])
                        acc[0] += float(d2.sum())
                        acc[1] += int(d2.size)
        for (kind, k), (ssum, cnt) in sorted(sums.items()):
            if cnt:
                sv_rows.append({"set": name, "pairs": kind, "dh_lo_m": DH_EDGES[k], "dh_hi_m": DH_EDGES[k + 1],
                                "n_pairs": cnt, "semivariogram_db2": ssum / (2 * cnt)})
        # deep-fade share by height, every heard pulse of the set
        for a, b2 in zip(H_EDGES[:-1], H_EDGES[1:]):
            s = allm & (h >= a) & (h < b2)
            if s.sum() >= 3:
                deep_rows.append({"set": name, "height_lo_m": a, "height_hi_m": b2, "heard": int(s.sum()),
                                  "median_db": float(np.median(M.resid[s])), "deep_share": float(np.mean(M.resid[s] < C.DEEP_DB)),
                                  "on_vertical_segments": int((s & (vert != "")).sum())})
    C.write_table(out / "height_vertical.csv", seg_rows)
    C.write_table(out / "height_profile.csv", prof_rows)
    C.write_table(out / "height_semivariogram.csv", sv_rows)
    C.write_table(out / "height_deep.csv", deep_rows)
    return {"segments": seg_rows, "profile": prof_rows, "semivariogram": sv_rows, "deep": deep_rows}
