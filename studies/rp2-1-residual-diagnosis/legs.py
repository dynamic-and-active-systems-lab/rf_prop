"""Flight legs and vertical segments from each flight's one-second track (uavrt_sim's tracks.csv).

A **leg** is a stretch of straight, level flight: the course over ground, taken between track points
LEG_SPAN_S apart, stays within LEG_COURSE_TOL_DEG of the stretch's first course, the drone moves at
least LEG_MIN_SPEED_M_S horizontally and changes height by less than LEG_MAX_CLIMB_M_S; a stretch
shorter than LEG_MIN_LENGTH_M is not a leg. A **vertical segment** is a stretch in which the drone
moves less than VERT_MAX_SPEED_M_S horizontally and climbs or descends at least VERT_MIN_RATE_M_S,
spanning at least VERT_MIN_SPAN_M of height: the take-off climbs, the descents to land and any
vertical leg. Each pulse takes the leg or segment of the track second nearest its time.

These are geometric labels for grouping pulses, chosen by looking at the tracks; nothing is fitted.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from common import UAVRT_SIM

TRACKS = {"cumbria": UAVRT_SIM / "validation" / "cumbria" / "tracks.csv",
          "ponui": UAVRT_SIM / "validation" / "ponui" / "tracks.csv",
          "collar": UAVRT_SIM / "validation" / "cumbria-dropped-tag" / "tracks.csv"}

LEG_SPAN_S = 4
LEG_COURSE_TOL_DEG = 20.0
LEG_MIN_SPEED_M_S = 2.0
LEG_MAX_CLIMB_M_S = 0.6
LEG_MIN_LENGTH_M = 150.0
VERT_MAX_SPEED_M_S = 1.5
VERT_MIN_RATE_M_S = 0.4
VERT_MIN_SPAN_M = 15.0


def _local_m(lat, lon, lat0, lon0):
    k = math.pi / 180.0 * 6371008.8
    return (lon - lon0) * k * math.cos(math.radians(lat0)), (lat - lat0) * k


def flight_segments(tr: pd.DataFrame) -> pd.DataFrame:
    """Per track second: leg id (-1 none), leg course, vertical segment id (-1 none)."""
    tr = tr.sort_values("utc_unix_s").reset_index(drop=True)
    ok = tr.drone_lat_deg.notna().to_numpy()
    t = tr.utc_unix_s.to_numpy(float)
    lat0, lon0 = float(tr.drone_lat_deg[ok].iloc[0]), float(tr.drone_lon_deg[ok].iloc[0])
    x, y = _local_m(tr.drone_lat_deg.to_numpy(float), tr.drone_lon_deg.to_numpy(float), lat0, lon0)
    h = tr.drone_above_takeoff_m.to_numpy(float)
    n = len(tr)
    a = np.clip(np.arange(n) - LEG_SPAN_S // 2, 0, n - 1)
    b = np.clip(np.arange(n) + LEG_SPAN_S // 2, 0, n - 1)
    dt = np.maximum(t[b] - t[a], 1e-9)
    vx, vy, vz = (x[b] - x[a]) / dt, (y[b] - y[a]) / dt, (h[b] - h[a]) / dt
    sp = np.hypot(vx, vy)
    course = np.degrees(np.arctan2(vx, vy)) % 360.0
    good = np.isfinite(sp) & np.isfinite(vz)
    leg = np.full(n, -1)
    leg_course = np.full(n, np.nan)
    cur, start_course, lid = [], None, 0

    def close(cur, lid):
        if len(cur) >= 2:
            length = math.hypot(x[cur[-1]] - x[cur[0]], y[cur[-1]] - y[cur[0]])
            if length >= LEG_MIN_LENGTH_M:
                c = math.degrees(math.atan2(x[cur[-1]] - x[cur[0]], y[cur[-1]] - y[cur[0]])) % 360.0
                leg[cur] = lid
                leg_course[cur] = c
                return lid + 1
        return lid

    for i in range(n):
        straight = good[i] and sp[i] >= LEG_MIN_SPEED_M_S and abs(vz[i]) < LEG_MAX_CLIMB_M_S
        if straight and cur and abs((course[i] - start_course + 180.0) % 360.0 - 180.0) <= LEG_COURSE_TOL_DEG:
            cur.append(i)
            continue
        lid = close(cur, lid)
        cur, start_course = ([i], course[i]) if straight else ([], None)
    lid = close(cur, lid)
    vert = np.full(n, -1)
    vid, cur = 0, []
    for i in range(n):
        v = good[i] and sp[i] < VERT_MAX_SPEED_M_S and abs(vz[i]) >= VERT_MIN_RATE_M_S
        if v and cur and np.sign(vz[i]) == np.sign(vz[cur[0]]):
            cur.append(i)
            continue
        if cur and np.nanmax(h[cur]) - np.nanmin(h[cur]) >= VERT_MIN_SPAN_M:
            vert[cur] = vid
            vid += 1
        cur = [i] if v else []
    if cur and np.nanmax(h[cur]) - np.nanmin(h[cur]) >= VERT_MIN_SPAN_M:
        vert[cur] = vid
    return pd.DataFrame({"utc_unix_s": t, "leg": leg, "leg_course_deg": leg_course, "vert": vert,
                         "climb": np.sign(vz)})


def label_pulses(P: pd.DataFrame) -> pd.DataFrame:
    """Leg and vertical-segment labels for every pulse: columns leg (str, '' for none), leg_course_deg,
    vert (str, '' for none)."""
    leg = np.full(len(P), "", dtype=object)
    course = np.full(len(P), np.nan)
    vert = np.full(len(P), "", dtype=object)
    for ds, path in TRACKS.items():
        T = pd.read_csv(path)
        for fid, tr in T.groupby("flight_id", sort=True):
            s = np.flatnonzero((P.flight_id == fid).to_numpy())
            if s.size == 0:
                continue
            seg = flight_segments(tr)
            tt = seg.utc_unix_s.to_numpy()
            j = np.clip(np.searchsorted(tt, P.utc_unix_s.to_numpy()[s]), 1, len(tt) - 1)
            j = np.where(np.abs(tt[j - 1] - P.utc_unix_s.to_numpy()[s]) < np.abs(tt[j] - P.utc_unix_s.to_numpy()[s]), j - 1, j)
            near = np.abs(tt[j] - P.utc_unix_s.to_numpy()[s]) <= 1.0
            lg, vt = seg.leg.to_numpy()[j], seg.vert.to_numpy()[j]
            for k, i in enumerate(s):
                if not near[k]:
                    continue
                if lg[k] >= 0:
                    leg[i] = f"{fid}#L{lg[k]:02d}"
                    course[i] = seg.leg_course_deg.to_numpy()[j[k]]
                if vt[k] >= 0:
                    vert[i] = f"{fid}#V{vt[k]:02d}{'up' if seg.climb.to_numpy()[j[k]] > 0 else 'down'}"
    return pd.DataFrame({"leg": leg, "leg_course_deg": course, "vert": vert})
