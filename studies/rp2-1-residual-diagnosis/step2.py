"""Step 2: the null (cause a). The half-wave dipole with its null filled to F dB below its peak
(patterns.py), the link rerun at every pulse with each, offsets refitted.

Tables:
- null_fill.csv: per F (the brief's values and the profile's) and set: the median residual in each
  elevation bin, MAD, 10-90% range, deep-fade share, slope, heard pulses at predicted SNR below 0 and
  below 6 dB.
- null_profile.csv: the robust loss against F per set, and its difference from the set's minimum.
  Loss: sum over heard pulses of Huber's rho (c = 1.345; P. J. Huber, Annals of Mathematical Statistics
  35 (1964) 73) of residual / s0, s0 fixed at the baseline's 1.4826 MAD for the set, so the scale does
  not move with F.
- null_bootstrap.csv: the best F over 200 block resamples (common.blocks), per set: percentiles.
- null_field.csv: w4-2's field comparison (detection.py) with w4-1's predictions (a check), the ideal dipole,
  the best F, and for cause g the two-ray model alone (ideal dipole and best F).
- null_csv_check.csv: the F = infinity file against rf_prop's closed-form dipole at every pulse.
"""

from __future__ import annotations

import math

import numpy as np

import common as C
import patterns
from step1 import ELEV_EDGES

HUBER_C = 1.345
PROFILE_SETS = {"primary": C.PRIMARY, "surveys": C.SURVEYS, "range line": C.RANGE_LINE, "survey A": ("survey A",),
                "survey B": ("survey B",), "collar": ("collar",), "Ponui": C.PONUI}
TABLE_SETS = PROFILE_SETS


def huber(z):
    a = np.abs(z)
    return np.where(a <= HUBER_C, 0.5 * z * z, HUBER_C * (a - 0.5 * HUBER_C))


def variants(S) -> dict[float, np.ndarray]:
    """Predicted power for every F of the profile (math.inf: the closed-form ideal dipole, w4-1's model)."""
    out = {}
    for f in patterns.F_PROFILE_DB:
        if math.isinf(f):
            out[f] = S.power0
            continue
        L = C.link_at_pulses(S.P, S.scs, str(S.pattern_dir / f"dipole_fill_{patterns.label(f)}.csv"), patterns.label(f))
        out[f] = C.blend_mix(L)
    return out


def loss(M: C.Model, m: np.ndarray, s0: float, w=None) -> float:
    r = M.resid[m]
    h = huber(r / s0)
    return float(h.sum() if w is None else np.sum(h * w[m]))


def run(S, out, R) -> dict:
    P = S.P
    V = variants(S)
    S.null_variants = V
    # The F = infinity CSV through the link, against the closed-form pattern.
    Linf = C.link_at_pulses(P, S.scs, str(S.pattern_dir / "dipole_fill_Finf.csv"), "Finf_csv")
    pinf = C.blend_mix(Linf)
    fin = np.isfinite(pinf) & np.isfinite(S.power0)
    dif = np.abs(pinf[fin] - S.power0[fin])
    gdif = np.abs(Linf["rx_gain_direct_dbi"] - S.L0["rx_gain_direct_dbi"])
    near_dif = np.abs(Linf["near_loss_db"] - S.L0["near_loss_db"])
    worst = int(np.argmax(np.where(fin, np.abs(pinf - S.power0), -1)))
    C.write_table(out / "null_csv_check.csv", [{
        "pulses": len(P), "finite_both": int(fin.sum()), "max_abs_difference_db": float(dif.max()),
        "p99_abs_difference_db": float(np.percentile(dif, 99)),
        "pulses_over_0p1_db": int((dif > 0.1).sum()),
        "max_abs_direct_gain_difference_db": float(np.nanmax(gdif)),
        "max_abs_near_loss_difference_db": float(np.nanmax(near_dif)),
        "worst_pulse_elevation_deg": float(S.depression[worst]),
        "worst_pulse_near_loss_db": float(S.L0["near_loss_db"][worst]),
        "worst_pulse_free_space_minus_near_db": float(
            20 * np.log10(S.L0["slant_range_m"][worst]) + 20 * np.log10(P.loc[worst, "dataset"] == "ponui" and 160.3e6 or 173.8e6)
            - 147.55 - S.L0["near_loss_db"][worst])}], digits=6)

    models = {f: C.Model(P, p, patterns.label(f)) for f, p in V.items()}
    # --- the table per F ---
    rows = []
    for f in patterns.F_PROFILE_DB:
        M = models[f]
        for name, grp in TABLE_SETS.items():
            m = C.mask(P, grp)
            st = C.stats(M, m)
            row = {"F_db": f, "in_brief_table": f in patterns.F_TABLE_DB, "set": name, "heard": st["n"],
                   "mad_db": st["mad_db"], "p10_p90_db": st["p10_p90_db"], "deep_share": st["deep_share"],
                   "slope": C.slope(M, m), "heard_psnr_below_0": int((m & (M.psnr < 0)).sum()),
                   "heard_psnr_below_6": int((m & (M.psnr < 6)).sum())}
            for a, b in zip(ELEV_EDGES[:-1], ELEV_EDGES[1:]):
                s = m & (S.depression >= a) & (S.depression < b)
                row[f"median_{a:g}_{min(b, 90):g}_deg_db"] = float(np.median(M.resid[s])) if s.sum() else math.nan
                row[f"pulses_{a:g}_{min(b, 90):g}_deg"] = int(s.sum())
            rows.append(row)
    C.write_table(out / "null_fill.csv", rows)

    # --- profile of the robust loss ---
    s0 = {name: C.robust_sd(S.M0.resid[C.mask(P, grp)]) for name, grp in PROFILE_SETS.items()}
    prof = []
    best = {}
    for name, grp in PROFILE_SETS.items():
        m = C.mask(P, grp)
        Ls = {f: loss(models[f], m, s0[name]) for f in patterns.F_PROFILE_DB}
        lmin = min(Ls.values())
        best[name] = min(Ls, key=lambda f: (Ls[f], f))
        for f in patterns.F_PROFILE_DB:
            prof.append({"set": name, "F_db": f, "loss": Ls[f], "loss_minus_min": Ls[f] - lmin, "scale_s0_db": s0[name]})
    # --- block bootstrap of the best F ---
    allm = C.mask(P, C.PRIMARY + C.HELD_OUT, heard=None)
    bl = C.blocks(P, S.east, S.north, allm)
    boot = {name: [] for name in PROFILE_SETS}
    for w in C.boot_weights(len(P), bl):
        Ms = {f: C.refit(P, V[f], w) for f in patterns.F_PROFILE_DB}
        for name, grp in PROFILE_SETS.items():
            m = C.mask(P, grp)
            Ls = {f: loss(Ms[f], m, s0[name], w) for f in patterns.F_PROFILE_DB}
            boot[name].append(min(Ls, key=lambda f: (Ls[f], f)))
    brow = []
    for name in PROFILE_SETS:
        v = np.array(boot[name])
        q = lambda p: float(np.quantile(v, p, method="inverted_cdf"))  # noqa: E731
        brow.append({"set": name, "best_F_db": best[name], "boot_p2.5": q(0.025), "boot_p16": q(0.16),
                     "boot_p50": q(0.5), "boot_p84": q(0.84), "boot_p97.5": q(0.975),
                     "boot_share_infinite": float(np.mean(np.isinf(v))), "resamples": len(v)})
    C.write_table(out / "null_profile.csv", prof)
    C.write_table(out / "null_bootstrap.csv", brow)
    S.best_F = best["primary"]
    S.boot_F = np.array(boot["primary"])

    # --- w4-2's field comparison, read-only ---
    import detection
    fr = [detection.expected_missed(P, P.power_dbm.to_numpy(), "w4-1 predictions"),
          detection.expected_missed(P, V[math.inf], "ideal dipole"),
          detection.expected_missed(P, V[S.best_F], f"best F ({patterns.label(S.best_F)})"),
          # cause g (step 1): the two-ray model alone, with the ideal dipole and with the best F
          detection.expected_missed(P, C.blend_mix(S.L0, which="near"), "two-ray alone"),
          detection.expected_missed(P, C.blend_mix(C.link_at_pulses(P, S.scs, str(S.pattern_dir / f"dipole_fill_{patterns.label(S.best_F)}.csv"),
                                                                      patterns.label(S.best_F)), which="near"),
                                    f"two-ray alone, best F ({patterns.label(S.best_F)})")]
    C.write_table(out / "null_field.csv", fr)
    return {"rows": rows, "profile": prof, "bootstrap": brow, "best": best, "field": fr, "models": models}
