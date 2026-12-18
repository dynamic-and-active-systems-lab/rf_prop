"""Step 7: the ranking. For each cause, how much of each finding it accounts for, on the primary set
(the three surveys and the range line, heard pulses at least 6 m above take-off).

The findings, as numbers:
- F1, deep fades: the deep-fade share minus the share w4-1's fading model gives at the same pulses
  (step6.simulate_losses: 100 seeds; its seed-to-seed sd is in remain_deep.csv);
- F2a, the slope's shortfall from 1 (common.slope);
- F2b, the share of heard pulses at predicted SNR below 6 dB;
- F3, the median residual at elevations of 60 degrees and above.

How much a cause accounts for, two ways (they differ because the causes overlap):
- alone: the finding with the baseline model minus the finding with only that cause's correction;
- last: the finding with every correction but that cause's minus the finding with all of them.
Corrections as step6.correct (a, g, c, d). For (b), the pendulum's gain change (step 3) is added to the
prediction on the surveys, unfitted. For (e) and (f), nothing is corrected; their part comes from
simulation: (e) the deep-fade share a Nakagami-m fast part would add over the Rician, both at a fast
variance the 5 to 20 m semivariogram allows and with shadowing set from the 80 to 160 m one (remain_tail.csv), (f) the slope's shortfall an exact model
gives with fading, noise and detection (remain_slope.csv, w4-1's and w4-2's curves).

Uncertainty: 2.5 to 97.5% of N_BOOT block-bootstrap resamples (common.blocks, w4-1's blocks of 240 m of
flown path within each tag and flight), offsets refitted per resample, fitted corrections (c, d)
refitted on the resample's weights; the best F and the fading simulation are held at the full sample's.

Tables: ranking.csv (one row per cause and finding), ranking_models.csv (each model set's findings
with bootstrap intervals).
"""

from __future__ import annotations

import math

import numpy as np

import common as C
import step6

SETS = ("", "a", "g", "c", "d", "agcd", "gcd", "acd", "agd", "agc", "b")
STEEP_DEG = 60.0


def model_for(S, use: str, w=None) -> C.Model:
    if use == "b":
        dg = np.nan_to_num(S.swing_dg["ideal"])
        M = C.Model(S.P, S.power0 + dg) if w is None else C.refit(S.P, S.power0 + dg, w)
        M.name = "b"
        return M
    return step6.correct(S, use, w)


def findings(S, M: C.Model, sim_deep: float, w=None) -> dict:
    P = S.P
    m = C.mask(P, C.PRIMARY)
    ww = None if w is None else w[m]
    r = M.resid[m]
    deep = float(np.average(r < C.DEEP_DB, weights=ww))
    steep = m & (S.depression >= STEEP_DEG)
    return {"F1_excess_deep_share": deep - sim_deep,
            "F2a_slope_shortfall": 1.0 - C.slope(M, m, w),
            "F2b_share_heard_psnr_below_6": float(np.average(M.psnr[m] < 6, weights=ww)),
            "F3_median_residual_60_90_db": float(C.wquantile(M.resid[steep], 50, None if w is None else w[steep]))}


EVIDENCE = {
    "a": "step 2: null fill against F (null_fill.csv, null_profile.csv, null_bootstrap.csv); tags A and B want opposite fills",
    "b": "step 3: tilt bound (swing_bound.csv) and the unfitted pendulum from the PX4 logs (swing_flight.csv, swing_hover.csv); surveys only",
    "c": "step 4: semivariogram by height difference over the vertical segments, raw and detrended (height_semivariogram.csv)",
    "d": "step 5: harmonics in azimuth, in-sample and carried between flights (direction_fit.csv, direction_carryover.csv)",
    "e": "step 6: Nakagami-m against the Rician at the allowed fast variance (remain_tail.csv); deep fades single or in runs (remain_deep.csv)",
    "f": "step 6: slope of an exact model with fading, noise and detection (remain_slope.csv)",
    "g": "step 1: residual against distance per flight and leg, blend, two-ray and P.1812 (distance_legs.csv, distance_slopes.csv)",
}
NAMES = {"a": "filled null", "b": "swing", "c": "height near the ground", "d": "direction term per tag",
         "e": "heavier fast-fading tail", "f": "regression effect and selection", "g": "distance trend (far model)"}


def run(S, out, R) -> dict:
    P = S.P
    idx = np.flatnonzero(C.mask(P, C.PRIMARY, heard=None))
    rf, nz = step6.simulate_losses(S, idx)
    heard = P.heard.to_numpy()[idx]
    sim_deep = float(((rf + nz)[:, heard] < C.DEEP_DB).mean())
    full = {u: findings(S, model_for(S, u), sim_deep) for u in SETS}
    keys = list(full[""])
    allm = C.mask(P, C.PRIMARY, heard=None)
    bl = C.blocks(P, S.east, S.north, allm)
    boot = {u: {k: [] for k in keys} for u in SETS}
    for w in C.boot_weights(len(P), bl):
        for u in SETS:
            f = findings(S, model_for(S, u, w), sim_deep, w)
            for k in keys:
                boot[u][k].append(f[k])
    boot = {u: {k: np.array(v) for k, v in d.items()} for u, d in boot.items()}
    mrows = []
    for u in SETS:
        for k in keys:
            lo, hi = C.ci(boot[u][k])
            mrows.append({"model": u or "baseline", "finding": k, "value": full[u][k], "boot_lo": lo, "boot_hi": hi})
    C.write_table(out / "ranking_models.csv", mrows)

    # (e) and (f) from step 6
    tail = [r for r in R["step6"]["tail"] if r["model"] == "a+g+c+d"]
    meas = [r for r in tail if r["law"] == "measured"][0]
    vf = meas["fast_variance_allowed_db2"]
    # Both laws at a fast variance the 5-20 m semivariogram allows, shadowing from the 80-160 m one.
    cands = [r for r in tail if r["law"] != "measured" and r["shadowing"] != "w4-1 sigma 3.6 dB"]
    ok = [r for r in cands if r["fast_variance_db2"] <= vf * 1.0001]
    nak = [r for r in ok if r["law"] == "nakagami"]
    ric = [r for r in ok if r["law"] == "rician"]
    e_allowed = (max(r["deep_share"] for r in nak) - max(r["deep_share"] for r in ric)) if nak and ric else math.nan
    e_gap = meas["deep_share"] - max(r["deep_share"] for r in ok) if ok else math.nan
    e_m05 = [r for r in cands if r["law"] == "nakagami" and r["parameter"] == 0.5][0]["deep_share"] - meas["deep_share"]
    sl = [r for r in R["step6"]["slope"] if r["set"] == "primary" and r["model"] == "baseline"][0]

    rows = []
    base = full[""]
    for c in "abcdefg":
        for k in keys:
            row = {"cause": c, "name": NAMES[c], "finding": k, "baseline": base[k]}
            if c in "acdg":
                alone = base[k] - full[c][k]
                last = full["agcd".replace(c, "")][k] - full["agcd"][k]
                row.update({"alone": alone, "alone_lo": C.ci(boot[""][k] - boot[c][k])[0], "alone_hi": C.ci(boot[""][k] - boot[c][k])[1],
                            "last": last, "last_lo": C.ci(boot["agcd".replace(c, "")][k] - boot["agcd"][k])[0],
                            "last_hi": C.ci(boot["agcd".replace(c, "")][k] - boot["agcd"][k])[1]})
            elif c == "b":
                alone = base[k] - full["b"][k]
                row.update({"alone": alone, "alone_lo": C.ci(boot[""][k] - boot["b"][k])[0], "alone_hi": C.ci(boot[""][k] - boot["b"][k])[1]})
            elif c == "e" and k == "F1_excess_deep_share":
                row.update({"alone": e_allowed, "note": "deepest Nakagami-m minus deepest Rician, both within the fast variance "
                                                         "the 5-20 m semivariogram allows (after corrections a, g, c, d); "
                                                         f"measured minus the deepest allowed law: {e_gap:.4f}; "
                                                         f"Nakagami m = 0.5 (variance not held) minus measured: {e_m05:.4f}"})
            elif c == "f" and k == "F2a_slope_shortfall":
                row.update({"alone": 1.0 - sl["slope_exact_model_w4-1_curve"],
                            "alone_lo": 1.0 - sl["slope_exact_model_w4-2_curve"],
                            "note": "1 - simulated slope of an exact model, w4-1's curve (alone) and w4-2's (alone_lo); "
                                    f"seed sd {sl['slope_exact_model_w4-1_curve_sd']:.3f}"})
            row["share_of_finding"] = row.get("alone", math.nan) / base[k] if base[k] else math.nan
            row["evidence"] = EVIDENCE[c]
            rows.append(row)
    C.write_table(out / "ranking.csv", rows)
    return {"rows": rows, "models": mrows, "full": full}
