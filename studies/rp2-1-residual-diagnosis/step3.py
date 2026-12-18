"""Step 3: swing (cause b).

The bound. For a pulse whose direct ray leaves the hanging antenna at theta0 = 90 - e degrees from its
+z axis (e the elevation of the drone seen from the tag; contract section 2: straight down is theta 0),
a tilt of the whip by up to tau degrees in any direction puts the ray anywhere from max(0, theta0 - tau)
to theta0 + tau from the axis. The dipole's gain rises monotonically from the axis to broadside, so the
largest drop is G(theta0) minus the smaller of the two end values and the largest rise is the largest
value in the range (G at 90 degrees if inside) minus G(theta0). Only the direct ray is considered, as
the brief asks (receiving gain), for the ideal dipole and the best F of step 2.

The pendulum (a diagnostic; nothing is fitted to it). Cable plus whip as a simple pendulum of length
PEND_L_M hung from the drone, small angles, each horizontal axis separately:
theta'' + 2 zeta omega0 theta' + omega0^2 theta = -a / L, omega0 = sqrt(g / L), a the drone's
horizontal acceleration (acceleration(): the derivative of PX4's estimated velocity), integrated with RK4 from
rest at the log's start. theta is the angle by which the whip's lower end swings toward north (east);
a drone accelerating north leaves it swinging south. Assumptions: a rigid line of fixed length, a
point mass at its end, no aerodynamic drag beyond the damping ratio PEND_ZETA (not measured; 0.05 is a
lightly damped guess), no rotor downwash, and the antenna's axis along the line. Period 2 pi sqrt(L/g)
= 4.49 s for L = 5.0 m, the brief's value. The gain change it implies at each pulse is the gain toward
the tag with the antenna tilted so, minus the gain hanging straight (rf_prop.antenna.antenna_axes_enu
with swing_tilt_deg and swing_azimuth_deg, antenna.gain_toward).

Tables: swing_bound.csv, swing_flight.csv (deep fades and residuals against the drone's tilt, its
acceleration and the pendulum's gain change, surveys only), swing_hover.csv (w4-1's hover pairs on the
surveys), swing_alignment.csv (PX4 positions against the pulses' own positions, a check on the time
alignment).
"""

from __future__ import annotations

import math

import numpy as np

import common as C
import patterns
import px4

TILTS_DEG = (5.0, 10.0, 20.0)
PEND_L_M = 5.0
PEND_ZETA = 0.05
G_M_S2 = 9.80665
PRIOR_S = 5.0
ACC_SMOOTH = 5              # samples at 10 Hz: 0.5 s
HOVER_MOVE_M = 0.5            # w4-1's hover pairs (fit_fading.hover_pairs)
HOVER_INTERVAL_FACTOR = 1.2


def gain_of(pattern, theta_deg):
    return np.asarray(pattern.gain_dbi(np.clip(theta_deg, 0.0, 180.0), 0.0), float)


def bound(pattern, theta0, tau):
    lo, hi = np.maximum(theta0 - tau, 0.0), np.minimum(theta0 + tau, 180.0)
    g0, glo, ghi = gain_of(pattern, theta0), gain_of(pattern, lo), gain_of(pattern, hi)
    with np.errstate(invalid="ignore"):
        drop = g0 - np.minimum(glo, ghi)
        top = np.where((lo <= 90.0) & (hi >= 90.0), gain_of(pattern, np.full_like(theta0, 90.0)), np.maximum(glo, ghi))
        rise = top - g0
    return drop, rise


def patterns_used(S):
    from rf_prop import antenna
    out = {"ideal": antenna.half_wave_dipole()}
    if math.isfinite(S.best_F):
        out[f"best {patterns.label(S.best_F)}"] = antenna.load_pattern_csv(S.pattern_dir / f"dipole_fill_{patterns.label(S.best_F)}.csv")
    return out


def bound_rows(S) -> list[dict]:
    P, M = S.P, S.M0
    theta0 = 90.0 - S.depression
    rows = []
    for pname, pat in patterns_used(S).items():
        for tau in TILTS_DEG:
            drop, rise = bound(pat, theta0, tau)
            change = np.maximum(drop, rise)
            for name, grp in list(C.POOLS.items()) + [("survey A", ("survey A",)), ("survey B", ("survey B",))]:
                m = C.mask(P, grp)
                deep = m & (M.resid < C.DEEP_DB)
                rows.append({"pattern": pname, "tilt_deg": tau, "set": name, "heard": int(m.sum()), "deep_fades": int(deep.sum()),
                             "median_largest_change_db": float(np.median(change[m])),
                             "p90_largest_change_db": float(np.percentile(change[m], 90)),
                             "share_heard_drop_ge_3db": float(np.mean(drop[m] >= 3)),
                             "share_heard_drop_ge_10db": float(np.mean(drop[m] >= 10)),
                             "share_deep_drop_ge_10db": float(np.mean(drop[deep] >= 10)) if deep.any() else math.nan,
                             "share_deep_drop_ge_3db": float(np.mean(drop[deep] >= 3)) if deep.any() else math.nan})
    return rows


def _rk4_pendulum(t, an, ae):
    """Swing angles (rad) toward north and east at times t (uniform grid), from accelerations."""
    w0 = math.sqrt(G_M_S2 / PEND_L_M)
    dt = float(t[1] - t[0])

    def f(state, a_n, a_e):
        thn, wn, the, we = state
        return np.array([wn, -2 * PEND_ZETA * w0 * wn - w0 * w0 * thn - a_n / PEND_L_M,
                         we, -2 * PEND_ZETA * w0 * we - w0 * w0 * the - a_e / PEND_L_M])

    st = np.zeros(4)
    out = np.zeros((len(t), 2))
    for i in range(len(t) - 1):
        a0n, a0e, a1n, a1e = an[i], ae[i], an[i + 1], ae[i + 1]
        amn, ame = 0.5 * (a0n + a1n), 0.5 * (a0e + a1e)
        k1 = f(st, a0n, a0e)
        k2 = f(st + 0.5 * dt * k1, amn, ame)
        k3 = f(st + 0.5 * dt * k2, amn, ame)
        k4 = f(st + dt * k3, a1n, a1e)
        st = st + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[i + 1] = st[0], st[2]
    return out


def acceleration(d):
    """Horizontal acceleration, north and east, m/s^2: the time derivative of PX4's estimated velocity
    (vehicle_local_position vx, vy, logged at 10 Hz), smoothed by a running mean over ACC_SMOOTH
    samples. The same topic's ax and ay are not used: logged at 10 Hz they are dominated by vibration
    (median 8.9 m/s^2 in steady survey flight, correlation 0.06 with the velocity's derivative)."""
    t = d["t_lp"]
    k = np.ones(ACC_SMOOTH) / ACC_SMOOTH
    out = []
    for v in (d["vn"], d["ve"]):
        g = np.gradient(np.nan_to_num(v), t)
        out.append(np.convolve(g, k, "same"))
    return out


def flight_features(S):
    """Per survey pulse: drone tilt at the pulse and its largest over the 5 s before, horizontal
    acceleration likewise, the pendulum's swing tilt and azimuth. NaN elsewhere."""
    P = S.P
    n = len(P)
    feat = {k: np.full(n, np.nan) for k in ("tilt_deg", "tilt_max5_deg", "acc_m_s2", "acc_max5_m_s2",
                                             "swing_tilt_deg", "swing_az_deg", "swing_tilt_max5_deg")}
    align = []
    t_p = P.utc_unix_s.to_numpy()
    for fid in px4.LOGS:
        d = px4.load(fid)
        s = np.flatnonzero((P.flight_id == fid).to_numpy())
        if d is None or s.size == 0:
            continue
        tilt = np.degrees(np.arccos(np.clip(np.cos(np.radians(d["roll_deg"])) * np.cos(np.radians(d["pitch_deg"])), -1, 1)))
        a_n, a_e = acceleration(d)
        acc = np.hypot(a_n, a_e)
        grid = np.arange(d["t_lp"][0], d["t_lp"][-1], 0.02)
        an = np.interp(grid, d["t_lp"], a_n)
        ae = np.interp(grid, d["t_lp"], a_e)
        th = _rk4_pendulum(grid, an, ae)
        sw_tilt = np.degrees(np.hypot(th[:, 0], th[:, 1]))
        sw_az = np.degrees(np.arctan2(th[:, 1], th[:, 0])) % 360.0
        for i in s:
            t = t_p[i]
            feat["tilt_deg"][i] = np.interp(t, d["t_att"], tilt)
            w = (d["t_att"] >= t - PRIOR_S) & (d["t_att"] <= t)
            feat["tilt_max5_deg"][i] = tilt[w].max() if w.any() else np.nan
            feat["acc_m_s2"][i] = np.interp(t, d["t_lp"], acc)
            w = (d["t_lp"] >= t - PRIOR_S) & (d["t_lp"] <= t)
            feat["acc_max5_m_s2"][i] = acc[w].max() if w.any() else np.nan
            j = int(np.clip(np.searchsorted(grid, t), 0, len(grid) - 1))
            feat["swing_tilt_deg"][i] = sw_tilt[j]
            feat["swing_az_deg"][i] = sw_az[j]
            w = (grid >= t - PRIOR_S) & (grid <= t)
            feat["swing_tilt_max5_deg"][i] = sw_tilt[w].max() if w.any() else np.nan
        # time alignment: PX4's position at each heard pulse's UTC time against the position logged with it
        h = s[P.heard.to_numpy()[s]]
        lat = np.interp(t_p[h], d["t_gp"], d["lat"])
        lon = np.interp(t_p[h], d["t_gp"], d["lon"])
        k = math.pi / 180 * 6371008.8
        dist = np.hypot((lon - P.lon_deg.to_numpy()[h]) * k * math.cos(math.radians(54.33)), (lat - P.lat_deg.to_numpy()[h]) * k)
        align.append({"flight_id": fid, "pulses": int(h.size), "median_distance_m": float(np.median(dist)),
                      "p95_distance_m": float(np.percentile(dist, 95)), "boot_to_utc_s": float(d["boot_to_utc_s"])})
    return feat, align


def swing_gain_change(S, feat, pattern) -> np.ndarray:
    """Gain toward the tag with the pendulum's tilt, minus hanging straight, dB, at survey pulses."""
    from rf_prop import antenna
    from rf_prop.types import Attitude
    P = S.P
    out = np.full(len(P), np.nan)
    el = np.radians(S.L0["elevation_at_rx_deg"])
    az = np.radians(S.L0["azimuth_rx_to_tx_deg"])
    de, dn, du = np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)
    for i in np.flatnonzero(np.isfinite(feat["swing_tilt_deg"])):
        att = Attitude(0.0, 0.0, float(P.yaw_deg.iat[i]))
        g0 = antenna.gain_toward(pattern, antenna.antenna_axes_enu("hanging", att), de[i], dn[i], du[i])
        ax = antenna.antenna_axes_enu("hanging", att, float(min(feat["swing_tilt_deg"][i], 90.0)), float(feat["swing_az_deg"][i]))
        g1 = antenna.gain_toward(pattern, ax, de[i], dn[i], du[i])
        out[i] = float(g1) - float(g0) if np.isfinite(g0) and np.isfinite(g1) else np.nan
    return out


def binned(S, m, x, edges, var, extra=None):
    M = S.M0
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        s = m & (x >= a) & (x < b)
        if s.sum() == 0:
            continue
        st = C.stats(M, s)
        rows.append({"variable": var, "bin_lo": a, "bin_hi": b, "heard": st["n"], "median_db": st["median_db"],
                     "mad_db": st["mad_db"], "deep_share": st["deep_share"], **(extra or {})})
    return rows


def hover_pairs(S, kinds=("survey", "range_line")):
    """w4-1's hover pairs (fit_fading.hover_pairs): consecutive heard pulses of one tag in one flight,
    no more than 1.2 pulse intervals apart, the drone moved less than 0.5 m in three dimensions."""
    P = S.P
    I, J = [], []
    base = (P.heard & P.fitted & (P.dataset == "cumbria") & P.kind.isin(kinds)).to_numpy()
    for fl in sorted(set(P.flight_id[base])):
        for t in sorted(set(P.tag[base])):
            idx = np.flatnonzero(base & (P.flight_id == fl).to_numpy() & (P.tag == t).to_numpy())
            if idx.size < 2:
                continue
            idx = idx[np.argsort(P.utc_unix_s.to_numpy()[idx], kind="stable")]
            dt = np.diff(P.utc_unix_s.to_numpy()[idx])
            mv = np.sqrt(np.diff(S.east[idx]) ** 2 + np.diff(S.north[idx]) ** 2 + np.diff(P.above_takeoff_m.to_numpy()[idx]) ** 2)
            ok = (dt <= HOVER_INTERVAL_FACTOR * float(np.median(dt))) & (mv < HOVER_MOVE_M)
            I.append(idx[:-1][ok])
            J.append(idx[1:][ok])
    return np.concatenate(I), np.concatenate(J)


def run(S, out, R) -> dict:
    P, M = S.P, S.M0
    rows_b = bound_rows(S)
    C.write_table(out / "swing_bound.csv", rows_b)
    feat, align = flight_features(S)
    S.swing_feat = feat
    C.write_table(out / "swing_alignment.csv", align)
    pats = patterns_used(S)
    dg = {k: swing_gain_change(S, feat, p) for k, p in pats.items()}
    S.swing_dg = dg
    m = C.mask(P, C.SURVEYS) & np.isfinite(feat["tilt_deg"])
    rows = []
    rows += binned(S, m, feat["tilt_deg"], (0, 5, 10, 15, 20, 90), "drone_tilt_deg")
    rows += binned(S, m, feat["tilt_max5_deg"], (0, 5, 10, 15, 20, 90), "drone_tilt_max_5s_deg")
    rows += binned(S, m, feat["acc_m_s2"], (0, 0.25, 0.5, 1, 2, 50), "drone_horizontal_acc_m_s2")
    rows += binned(S, m, feat["acc_max5_m_s2"], (0, 0.5, 1, 2, 3, 50), "drone_horizontal_acc_max_5s_m_s2")
    rows += binned(S, m, feat["swing_tilt_deg"], (0, 2, 5, 10, 20, 90), "pendulum_tilt_deg")
    for k, v in dg.items():
        rows += binned(S, m, v, (-np.inf, -10, -3, -1, 1, 3, np.inf), f"pendulum_gain_change_db ({k})")
        ok = m & np.isfinite(v)
        b = np.polyfit(v[ok], M.resid[ok], 1)[0] if np.ptp(v[ok]) > 0 else math.nan
        from scipy.stats import spearmanr
        rho = spearmanr(v[ok], M.resid[ok]).statistic
        deep = ok & (M.resid < C.DEEP_DB)
        rows.append({"variable": f"residual on pendulum gain change ({k})", "heard": int(ok.sum()),
                     "slope_db_per_db": b, "spearman": float(rho),
                     "pulses_gain_change_below_minus3db": int((ok & (v < -3)).sum()),
                     "deep_fades_gain_change_below_minus3db": int((deep & (v < -3)).sum()),
                     "deep_fades": int(deep.sum()),
                     "median_abs_gain_change_db": float(np.median(np.abs(v[ok]))),
                     "p99_abs_gain_change_db": float(np.percentile(np.abs(v[ok]), 99))})
    # drone tilt and acceleration: medians at deep fades and at the rest
    for k in ("tilt_deg", "tilt_max5_deg", "acc_m_s2", "acc_max5_m_s2", "swing_tilt_deg", "swing_tilt_max5_deg"):
        deep = m & (M.resid < C.DEEP_DB)
        rest = m & ~(M.resid < C.DEEP_DB)
        from scipy.stats import mannwhitneyu
        rows.append({"variable": f"{k}: deep fades against the rest", "heard": int(m.sum()), "deep_fades": int(deep.sum()),
                     "median_deep": float(np.median(feat[k][deep])), "median_rest": float(np.median(feat[k][rest])),
                     "mann_whitney_p": float(mannwhitneyu(feat[k][deep], feat[k][rest]).pvalue)})
    C.write_table(out / "swing_flight.csv", rows)
    # hover pairs on the surveys
    I, J = hover_pairs(S)
    sv = P.kind.to_numpy()[I] == "survey"
    hv = []
    d = M.delta[J] - M.delta[I]
    hv.append({"pairs": int(len(I)), "pairs_survey": int(sv.sum()), "pairs_range_line": int((~sv).sum()),
               "sigma_per_pulse_db": C.robust_sd(d) / math.sqrt(2), "sigma_per_pulse_survey_db": C.robust_sd(d[sv]) / math.sqrt(2)})
    Is, Js = I[sv], J[sv]
    dd = np.abs(d[sv])
    from scipy.stats import spearmanr
    for k in ("tilt_deg", "acc_m_s2", "swing_tilt_deg"):
        x = np.abs(feat[k][Js] - feat[k][Is])
        ok = np.isfinite(x)
        hv.append({"quantity": f"|pair difference| against |change in {k}|", "pairs": int(ok.sum()),
                   "spearman": float(spearmanr(x[ok], dd[ok]).statistic), "p": float(spearmanr(x[ok], dd[ok]).pvalue)})
    for k, v in dg.items():
        x = np.abs(v[Js] - v[Is])
        ok = np.isfinite(x)
        hv.append({"quantity": f"|pair difference| against |change in pendulum gain change| ({k})", "pairs": int(ok.sum()),
                   "spearman": float(spearmanr(x[ok], dd[ok]).statistic), "p": float(spearmanr(x[ok], dd[ok]).pvalue),
                   "median_abs_change_db": float(np.median(x[ok]))})
    C.write_table(out / "swing_hover.csv", hv)
    return {"bound": rows_b, "flight": rows, "hover": hv, "align": align}
