"""Step 6: what remains (causes e and f), after the corrections steps 1 to 5 support.

The corrections (correct()), each optional:
- a: the half-wave dipole with its null filled to the best F of step 2 (pooled primary set);
- g: the two-ray (near) model alone at every distance, in place of the blend with ITU-R P.1812
  (step 1 finds the distance trend beyond 250 m comes from the far model). Nothing is fitted;
- c: over each vertical segment (legs.py), the segment's quadratic trend of the residual against
  height (step4.trend) is taken out; fitted, in-sample, on those pulses only;
- d: per tag and elevation band (step 5), the fitted first and second harmonics in azimuth, only where
  the tag was heard from at least MIN_OCTANTS of the 8 octants with 5 pulses each (so the fit does not
  extrapolate); fitted, in-sample;
- b (swing) is not applied: step 3 finds nothing to correct (but step 7 gives what the unfitted
  pendulum would change).
(a) and (g) change the predicted power; (c) and (d) are fitted to the residual left by the corrections
before them and added to the prediction; offsets are refitted after each.

Then:
- remain_deep.csv: the deep-fade share, measured and simulated with w4-1's fading (K 0 dB, sigma
  3.6 dB, 80 m, 1.7 dB of noise; rf_prop's FadingField through w4-1's fading_stats.Simulation, 100
  seeds), and whether deep fades come singly or in runs: a deep fade is single when both neighboring
  pulses of the same tag in time (one pulse interval, about 1.5 s, either side) were heard and are not
  deep, in a run when either neighbor is deep, and next to a miss otherwise. The simulated pulses are
  classified the same way (a simulated pulse is never missed).
- remain_slope.csv: the slope measured, and simulated with an exact median model: true predicted SNR =
  the model's plus w4-1's fading (centered as w4-2's field comparison centers it), measured = that plus
  1.7 dB of noise, heard with probability w4-1's detection curve (fit_fading.detection_level: the
  isotonic share heard against predicted SNR) at the true SNR; the slope is then formed exactly as the
  measured one. The same with w4-2's per-pulse curve (uavrt_detection, tag's setting) at
  P/N0 = SNR + 16.4 dB, as a check on the curve's influence.
- remain_tail.csv: Nakagami-m (m 0.5 to 1 and the m whose spread the data allow) against the Rician:
  quantiles of the residual a fast-fading law gives when combined with Gaussian shadowing and 1.7 dB of
  noise, by Monte Carlo (N_MC draws, fixed seed), centered on the median. The fast part's power gain is
  Gamma(m, 1/m) for Nakagami-m (M. Nakagami, "The m-distribution," in Statistical Methods in Radio Wave
  Propagation, Pergamon, 1960) and |sqrt(K/(K+1)) + sqrt(1/(K+1)) z|^2, z complex unit normal, for the
  Rician (Rice 1948), its loss -10 log10 G + 10 log10 median G (contract section 13). Shadowing sigma
  is set two ways: w4-1's 3.6 dB, and the value that, with that law's fast variance, matches the
  measured semivariogram at 80 to 160 m. The variance the 5 to 20 m semivariogram allows the fast part
  is gamma(5-20) - sigma_n^2 - sigma_s^2 mean(1 - exp(-d/80 m)) over those pairs.
"""

from __future__ import annotations

import math

import numpy as np

import common as C
import patterns
import step4
import step5

MIN_OCTANTS = 6
N_MC = 2_000_000
MC_SEED = 20261218
DET_SEED = 20261219
M_GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5, 2.0, 3.0)
K_GRID_DB = (-math.inf, -3.0, 0.0, 3.0, 6.0, 10.0)
P_OVER_N0_MINUS_SNR_DB = 16.4      # w4-2 item 1


def good_direction_cells(S) -> set:
    out = set()
    for g, band, m in step5.cells(S):
        if m.sum() < 12:
            continue
        cover = np.histogram(S.az_from_tag[m], bins=np.arange(0, 361, 45))[0]
        if (cover >= 5).sum() >= MIN_OCTANTS:
            out.add((g, band))
    return out


def height_correction(S, M: C.Model) -> np.ndarray:
    P = S.P
    corr = np.zeros(len(P))
    vert, tag = P.vert.to_numpy(), P.tag.to_numpy()
    m = C.mask(P, C.PRIMARY + C.HELD_OUT + ("long-range B",)) & (vert != "")
    for key in sorted(set(zip(vert[m], tag[m]))):
        s = m & (vert == key[0]) & (tag == key[1])
        if s.sum() < 6:
            continue
        corr[s] = step4.trend(S.h_tag[s], M.resid[s])
    return corr


def direction_correction(S, M: C.Model, w=None) -> np.ndarray:
    good = good_direction_cells(S)
    corr = np.zeros(len(S.P))
    for g, band, m in step5.cells(S):
        if (g, band) not in good:
            continue
        ww = None if w is None else w[m]
        c = step5.fit(S.az_from_tag[m], M.resid[m], ww)
        corr[m] = step5.design(S.az_from_tag[m])[:, 1:] @ c[1:]
    return corr


def power_of(S, a: bool, g: bool) -> np.ndarray:
    if not a and not g:
        return S.power0
    if a and math.isfinite(S.best_F):
        L = C.link_at_pulses(S.P, S.scs, str(S.pattern_dir / f"dipole_fill_{patterns.label(S.best_F)}.csv"), patterns.label(S.best_F))
    else:
        L = S.L0
    return C.blend_mix(L, which="near" if g else "blend")


def correct(S, use: str, w=None) -> C.Model:
    """The model with the corrections named by the letters in use (any of 'agcd'); w: bootstrap weights
    (offsets refitted on them; the fitted corrections (c, d) are refitted with them where w is given)."""
    power = power_of(S, "a" in use, "g" in use).copy()
    mk = (lambda p: C.Model(S.P, p)) if w is None else (lambda p: C.refit(S.P, p, w))
    M = mk(power)
    if "c" in use:
        power = power + height_correction(S, M)
        M = mk(power)
    if "d" in use:
        power = power + direction_correction(S, M, w)
        M = mk(power)
    M.name = use
    return M


# --- simulation of w4-1's fading at the pulses ------------------------------------------------------


def simulate_losses(S, idx: np.ndarray) -> np.ndarray:
    """w4-1's fading loss (K, sigma, d_c) plus its 1.7 dB of noise at the pulses idx, (seeds, n), each
    group's median over its heard fitted pulses removed (as the offset would)."""
    import fading_stats as fst
    P = S.P
    key = ("sim", tuple(idx[:5]), idx.size)
    cache = S.__dict__.setdefault("_sim_cache", {})
    if key in cache:
        return cache[key]
    ps = fst.PulseSet(P.tag.to_numpy()[idx], P.flight_id.to_numpy()[idx], S.east[idx], S.north[idx])
    sim = fst.Simulation(S.scs["cumbria"], ps, P.lat_deg.to_numpy()[idx], P.lon_deg.to_numpy()[idx], P.amsl_m.to_numpy()[idx],
                         C.SEEDS, C.NOISE_SEED)
    Lf = sim.fast(C.K_DB) + C.SIGMA_DB * sim.shadow(C.DC_M)
    noise = C.SIGMA_N_DB * sim.noise
    grp = P.group.to_numpy()[idx]
    ref = (P.heard & P.fitted).to_numpy()[idx]
    resid_f = -Lf
    for g in set(grp):
        m = grp == g
        resid_f[:, m] -= np.median(resid_f[:, m & ref], axis=1, keepdims=True)
    cache[key] = (resid_f, noise)
    return cache[key]


def neighbours(S, idx_all: np.ndarray):
    """For each pulse in idx_all (heard and missed of the primary set), its previous and next pulse of the
    same tag and flight in time, as positions in idx_all (-1 at the ends)."""
    P = S.P
    t = P.utc_unix_s.to_numpy()[idx_all]
    key = P.group.to_numpy()[idx_all] + "|" + P.flight_id.to_numpy()[idx_all]
    prev = np.full(idx_all.size, -1)
    nxt = np.full(idx_all.size, -1)
    for k in sorted(set(key)):
        pos = np.flatnonzero(key == k)
        pos = pos[np.argsort(t[pos], kind="stable")]
        prev[pos[1:]] = pos[:-1]
        nxt[pos[:-1]] = pos[1:]
    return prev, nxt


def classify(deep: np.ndarray, heard: np.ndarray, prev: np.ndarray, nxt: np.ndarray):
    """Counts of deep fades that are single, in a run, or next to a miss."""
    single = run = miss = 0
    for i in np.flatnonzero(deep):
        nb = [j for j in (prev[i], nxt[i]) if j >= 0]
        if any(heard[j] and deep[j] for j in nb):
            run += 1
        elif all(heard[j] for j in nb) and len(nb) == 2:
            single += 1
        else:
            miss += 1
    return single, run, miss


def deep_rows(S, models: dict) -> list[dict]:
    P = S.P
    rows = []
    for setname, grp in (("primary", C.PRIMARY), ("surveys", C.SURVEYS), ("range line", C.RANGE_LINE)):
        allp = np.flatnonzero(C.mask(P, grp, heard=None))
        heard = P.heard.to_numpy()[allp]
        prev, nxt = neighbours(S, allp)
        rf, nz = simulate_losses(S, allp)
        sim_r = rf + nz
        sd = sim_r < C.DEEP_DB
        sim_counts = np.array([classify(sd[s], np.ones(allp.size, bool), prev, nxt) for s in range(sd.shape[0])])
        sim_share = sd[:, heard].mean(axis=1)
        for name, M in models.items():
            r = M.resid[allp]
            deep = heard & (r < C.DEEP_DB)
            sgl, rn, ms = classify(deep, heard, prev, nxt)
            p = deep.sum() / heard.sum()
            rows.append({"set": setname, "model": name, "heard": int(heard.sum()), "deep_fades": int(deep.sum()),
                         "deep_share": float(p), "single": sgl, "in_run": rn, "next_to_miss": ms,
                         "share_single": sgl / max(deep.sum(), 1),
                         "share_single_if_independent": float((1 - p) ** 2),
                         "sim_deep_share_mean": float(sim_share.mean()), "sim_deep_share_sd": float(sim_share.std(ddof=1)),
                         "excess_over_sim": float(p - sim_share.mean()),
                         "sim_share_single_mean": float(np.mean(sim_counts[:, 0] / np.maximum(sim_counts.sum(axis=1), 1)))})
    return rows


def detection_curve_w41():
    import fit_fading as ff
    ctx = ff.Context(ff.PREDICTIONS)
    _, _, (xs, iso), _ = ff.detection_level(ctx)
    return xs, iso


def detection_curve_w42():
    import pandas as pd
    out = {}
    for t, s in (("A", "cumbria_tag_a"), ("B", "cumbria_tag_b")):
        cv = pd.read_csv(C.DETECTION / "uavrt_detection" / s / "curve.csv")
        out[t] = (cv.pn0_dbhz.to_numpy(float), np.maximum.accumulate(cv.share_reported.to_numpy(float)))
    return out


def simulated_slope(S, M: C.Model, grp, curve: str) -> tuple[float, float, float]:
    """Mean and seed-to-seed sd of the slope an exact model gives with fading, noise and detection; and
    the mean share heard."""
    P = S.P
    idx = np.flatnonzero(C.mask(P, grp, heard=None))
    rf, nz = simulate_losses(S, idx)
    x = M.psnr[idx]
    g = P.group.to_numpy()[idx]
    tag = P.tag.to_numpy()[idx]
    rng = np.random.default_rng(DET_SEED)
    true = x[None, :] + rf
    if curve == "w4-1":
        xs, iso = detection_curve_w41()
        p = np.interp(true, xs, iso, left=0.0, right=float(iso[-1]))
    else:
        cv = detection_curve_w42()
        p = np.zeros_like(true)
        for t in ("A", "B"):
            m = tag == t
            p[:, m] = np.interp(true[:, m] + P_OVER_N0_MINUS_SNR_DB, *cv[t], left=0.0, right=1.0)
    heard = rng.random(p.shape) < p
    meas = true + nz
    slopes, shares = [], []
    for s in range(true.shape[0]):
        k = heard[s] & (x >= C.CAL_MIN_PSNR_DB)
        slopes.append(C.within_slope(x[k], meas[s, k], g[k]))
        shares.append(heard[s].mean())
    return float(np.mean(slopes)), float(np.std(slopes, ddof=1)), float(np.mean(shares))


def slope_rows(S, models: dict) -> list[dict]:
    P = S.P
    rows = []
    for setname, grp in (("primary", C.PRIMARY), ("surveys", C.SURVEYS), ("range line", C.RANGE_LINE),
                         ("survey A", ("survey A",)), ("survey B", ("survey B",)),
                         ("range line A", ("range line A",)), ("range line B", ("range line B",))):
        for name, M in models.items():
            m = C.mask(P, grp)
            meas = C.slope(M, m)
            row = {"set": setname, "model": name, "slope_measured": meas,
                   "heard_psnr_below_0": int((m & (M.psnr < 0)).sum()), "heard_psnr_below_6": int((m & (M.psnr < 6)).sum())}
            for curve in ("w4-1", "w4-2"):
                mu, sd, sh = simulated_slope(S, M, grp, curve)
                row[f"slope_exact_model_{curve}_curve"] = mu
                row[f"slope_exact_model_{curve}_curve_sd"] = sd
                row[f"share_heard_simulated_{curve}_curve"] = sh
                row[f"gap_model_error_{curve}_curve"] = mu - meas
            row["share_heard_measured"] = float(P.heard.to_numpy()[C.mask(P, grp, heard=None)].mean())
            rows.append(row)
    return rows


# --- the tail ----------------------------------------------------------------------------------------


def fast_db(law: str, par: float, n: int, rng) -> np.ndarray:
    if law == "nakagami":
        G = rng.gamma(par, 1.0 / par, n)
    else:
        K = 0.0 if math.isinf(par) and par < 0 else 10 ** (par / 10)
        z = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2)
        G = np.abs(math.sqrt(K / (K + 1)) + math.sqrt(1 / (K + 1)) * z) ** 2
    L = -10 * np.log10(G)
    return L - np.median(L)


def tail_rows(S, M: C.Model, label: str) -> list[dict]:
    import fading_stats as fst
    P = S.P
    m = C.mask(P, C.PRIMARY)
    idx = np.flatnonzero(m)
    ps = fst.PulseSet(P.group.to_numpy()[idx], P.flight_id.to_numpy()[idx], S.east[idx], S.north[idx],
                      P.above_takeoff_m.to_numpy()[idx], 5.0)
    r = M.resid[idx]
    st = dict(zip(ps.names, ps.statistics(r[None, :])[0]))
    # mean (1 - exp(-d/d_c)) over the pairs in the 5-20 m and 80-160 m bins
    d = np.hypot(S.east[idx][ps.pi] - S.east[idx][ps.pj], S.north[idx][ps.pi] - S.north[idx][ps.pj])
    sel520 = (d >= 5) & (d < 20)
    sel80 = (d >= 80) & (d < 160)
    g520 = float(np.mean((r[ps.pi][sel520] - r[ps.pj][sel520]) ** 2) / 2)
    g80 = float(np.mean((r[ps.pi][sel80] - r[ps.pj][sel80]) ** 2) / 2)
    rho520 = float(np.mean(1 - np.exp(-d[sel520] / C.DC_M)))
    rho80 = float(np.mean(1 - np.exp(-d[sel80] / C.DC_M)))
    sn2 = C.SIGMA_N_DB ** 2
    # the two equations: g520 = vf + sn2 + s2 rho520; g80 = vf + sn2 + s2 rho80
    s2 = (g80 - g520) / (rho80 - rho520)
    vf_allowed = g520 - sn2 - s2 * rho520
    q = np.percentile(r, [2, 5, 10, 25])
    rows = [{"model": label, "law": "measured", "parameter": math.nan, "pulses": int(idx.size),
             "q02_db": q[0], "q05_db": q[1], "q10_db": q[2], "q25_db": q[3], "deep_share": float(np.mean(r < C.DEEP_DB)),
             "gamma_5_20_db2": g520, "gamma_80_160_db2": g80, "fast_variance_allowed_db2": vf_allowed,
             "shadowing_sigma_from_semivariogram_db": math.sqrt(max(s2, 0.0)),
             "w4_1_gamma_5_10": st["pooled:gamma_5_10"], "w4_1_gamma_10_20": st["pooled:gamma_10_20"]}]
    rng = np.random.default_rng(MC_SEED)
    shadow = rng.standard_normal(N_MC)
    noise = rng.standard_normal(N_MC) * C.SIGMA_N_DB
    cands = [("nakagami", mm) for mm in M_GRID] + [("rician", k) for k in K_GRID_DB]
    for ci, (law, par) in enumerate(cands):
        f = fast_db(law, par, N_MC, np.random.default_rng([MC_SEED, ci + 1]))
        vf = float(np.var(f))
        for mode, sig in (("w4-1 sigma 3.6 dB", C.SIGMA_DB),
                          ("sigma from the 80-160 m semivariogram", math.sqrt(max((g80 - vf - sn2) / rho80, 0.0)))):
            x = -(f + sig * shadow) + noise
            x = x - np.median(x)
            qq = np.percentile(x, [2, 5, 10, 25])
            rows.append({"model": label, "law": law, "parameter": par, "shadowing": mode, "shadowing_sigma_db": sig,
                         "fast_sd_db": math.sqrt(vf), "fast_variance_db2": vf,
                         "implied_gamma_5_20_db2": vf + sn2 + sig * sig * rho520,
                         "q02_db": qq[0], "q05_db": qq[1], "q10_db": qq[2], "q25_db": qq[3],
                         "deep_share": float(np.mean(x < C.DEEP_DB))})
    return rows


MODEL_SETS = {"baseline": "", "a": "a", "g": "g", "a+g": "ag", "a+g+c": "agc", "a+g+c+d": "agcd", "a+c+d": "acd"}


def run(S, out, R) -> dict:
    models = {name: correct(S, use) for name, use in MODEL_SETS.items()}
    S.corrected = models
    dr = deep_rows(S, models)
    C.write_table(out / "remain_deep.csv", dr)
    sr = slope_rows(S, {k: models[k] for k in ("baseline", "a+g+c+d", "a+c+d")})
    C.write_table(out / "remain_slope.csv", sr)
    tr = tail_rows(S, models["baseline"], "baseline") + tail_rows(S, models["a+g+c+d"], "a+g+c+d")
    C.write_table(out / "remain_tail.csv", tr)
    corr_rows = [{"correction": k, "letters": v} for k, v in MODEL_SETS.items()]
    corr_rows += [{"correction": "direction cells fitted (d)", "letters": f"{g}, {b}"} for g, b in sorted(good_direction_cells(S))]
    C.write_table(out / "remain_corrections.csv", corr_rows)
    return {"deep": dr, "slope": sr, "tail": tr}
