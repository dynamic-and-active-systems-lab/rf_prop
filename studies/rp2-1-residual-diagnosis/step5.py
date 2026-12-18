"""Step 5: a direction term per tag (cause d).

Per tag and set, the residual of heard pulses is fitted by ordinary least squares as
a0 + a1 cos(phi) + b1 sin(phi) + a2 cos(2 phi) + b2 sin(2 phi), phi the azimuth of the drone seen from
the tag, separately at elevations of 60 degrees and above and below 60 degrees. Reported: the variance
removed (1 - var(after) / var(before), each about its own mean), the MAD and the deep-fade share before
and after (after: residual minus the fitted harmonics, recentred on its median, as a refitted offset
would). The harmonics' amplitude and the azimuth of the strongest direction are given too.

Carry-over: for each survey tag, fit on two survey flights and test on the third (the fitted harmonics
without a0, the test set recentred on its own median); and the three surveys' fit applied to the range
line. An azimuth bin the training flights do not cover is extrapolated; the test says so with the
share of test pulses whose azimuth lies within 22.5 degrees of a training pulse.

Tables: direction_fit.csv, direction_carryover.csv. direction_correction() gives the fitted term at
every pulse, for step 6.
"""

from __future__ import annotations

import math

import numpy as np

import common as C

STEEP_DEG = 60.0
UNITS = ("survey A", "survey B", "range line A", "range line B", "collar", "Ponui CH19", "Ponui Mauri")


def design(phi_deg):
    p = np.radians(phi_deg)
    return np.column_stack([np.ones_like(p), np.cos(p), np.sin(p), np.cos(2 * p), np.sin(2 * p)])


def fit(phi, r, w=None):
    X = design(phi)
    if w is None:
        return np.linalg.lstsq(X, r, rcond=None)[0]
    sw = np.sqrt(w)
    return np.linalg.lstsq(X * sw[:, None], r * sw, rcond=None)[0]


def summary(r, rr):
    """before r and after rr (recentred)."""
    rr = rr - np.median(rr)
    return {"var_before_db2": float(np.var(r)), "var_after_db2": float(np.var(rr)),
            "variance_removed": float(1 - np.var(rr) / np.var(r)),
            "mad_before_db": C.mad(r), "mad_after_db": C.mad(rr),
            "deep_share_before": float(np.mean(r < C.DEEP_DB)), "deep_share_after": float(np.mean(rr < C.DEEP_DB))}


def cells(S, groups=UNITS):
    P = S.P
    for g in groups:
        m = C.mask(P, (g,))
        for band, sel in (("below 60 deg", S.depression < STEEP_DEG), ("60 deg and above", S.depression >= STEEP_DEG)):
            yield g, band, m & sel


def direction_correction(S, M: C.Model, w=None) -> np.ndarray:
    """The fitted harmonics (without a0) at every heard pulse of the units, fitted in-sample; 0 elsewhere."""
    corr = np.zeros(len(S.P))
    for g, band, m in cells(S):
        if m.sum() < 12:
            continue
        ww = None if w is None else w[m]
        if ww is not None and (ww > 0).sum() < 12:
            continue
        c = fit(S.az_from_tag[m], M.resid[m], ww)
        corr[m] = design(S.az_from_tag[m])[:, 1:] @ c[1:]
    return corr


def run(S, out, R) -> dict:
    P, M = S.P, S.M0
    rows = []
    for g, band, m in cells(S):
        if m.sum() < 12:
            rows.append({"group": g, "elevation": band, "heard": int(m.sum()), "note": "fewer than 12 pulses; not fitted"})
            continue
        phi, r = S.az_from_tag[m], M.resid[m]
        c = fit(phi, r)
        rr = r - design(phi)[:, 1:] @ c[1:]
        grid = np.arange(0.0, 360.0, 1.0)
        term = design(grid)[:, 1:] @ c[1:]
        cover = np.histogram(phi, bins=np.arange(0, 361, 45))[0]
        rows.append({"group": g, "elevation": band, "heard": int(m.sum()), **summary(r, rr),
                     "first_harmonic_amplitude_db": float(math.hypot(c[1], c[2])),
                     "second_harmonic_amplitude_db": float(math.hypot(c[3], c[4])),
                     "strongest_from_deg": float(grid[np.argmax(term)]), "term_range_db": float(np.ptp(term)),
                     "octants_with_5_pulses": int((cover >= 5).sum())})
    C.write_table(out / "direction_fit.csv", rows)

    carry = []
    fl = P.flight_id.to_numpy()
    for g in ("survey A", "survey B"):
        for band, sel in (("below 60 deg", S.depression < STEEP_DEG), ("60 deg and above", S.depression >= STEEP_DEG)):
            base = C.mask(P, (g,)) & sel
            flights = sorted(set(fl[base]))
            tests = [(f, base & (fl != f), base & (fl == f)) for f in flights]
            tests.append(("range line", base, C.mask(P, ("range line " + g[-1],)) & sel))
            for name, tr, te in tests:
                if tr.sum() < 12 or te.sum() < 5:
                    continue
                c = fit(S.az_from_tag[tr], M.resid[tr])
                r = M.resid[te]
                rr = r - design(S.az_from_tag[te])[:, 1:] @ c[1:]
                dphi = np.abs((S.az_from_tag[te][:, None] - S.az_from_tag[tr][None, :] + 180) % 360 - 180).min(axis=1)
                carry.append({"group": g, "elevation": band, "test": name, "train_pulses": int(tr.sum()),
                              "test_pulses": int(te.sum()), **summary(r, rr),
                              "test_share_within_22p5deg_of_training": float(np.mean(dphi <= 22.5))})
    C.write_table(out / "direction_carryover.csv", carry)
    return {"fit": rows, "carry": carry}
