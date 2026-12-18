"""The report's figures, drawn from the study's results (not compared by --check: PNG bytes depend on
the matplotlib version and fonts). Colors: the first slots of the dataviz skill's validated default
palette, light mode."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import common as C

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def where(S, R, path: Path):
    import matplotlib.pyplot as plt
    rows = R["step1"]["where"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    def center(r):
        lo, hi = r["bin_lo"], r["bin_hi"]
        if not math.isfinite(lo):
            return hi - 3.0
        if not math.isfinite(hi):
            return lo + 3.0
        return math.sqrt(max(lo, 10.0) * hi) if r["variable"] == "ground_distance_m" else 0.5 * (lo + hi)

    for ax, var, label in zip(axes, ("elevation_deg", "ground_distance_m", "predicted_snr_db"),
                              ("Elevation of the drone seen from the tag (deg)", "Ground distance (m), log scale",
                               "Predicted SNR (dB); end bins open")):
        for setname, col in (("survey A", BLUE), ("survey B", ORANGE), ("range line A", AQUA), ("range line B", YELLOW)):
            rr = sorted((r for r in rows if r["variable"] == var and r["set"] == setname and r["heard"] >= 5), key=center)
            ax.plot([center(r) for r in rr], [r["median_db"] for r in rr], "-o", color=col, lw=2, ms=4, label=setname)
        ax.axhline(0, color=TEXT2, lw=0.8)
        if var == "ground_distance_m":
            ax.set_xscale("log")
        ax.set_xlabel(label, color=TEXT, fontsize=9)
        _style(ax)
    axes[0].set_ylabel("Median residual (dB)", color=TEXT, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Where the misfit is: median residual of heard pulses, ideal dipole, default blend", color=TEXT, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def distance(S, R, path: Path):
    import matplotlib.pyplot as plt
    P = S.P
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, grp in zip(axes, ("range line A", "range line B")):
        m = C.mask(P, (grp,))
        d = S.d[m]
        edges = np.array([30, 60, 100, 150, 200, 300, 400, 500, 600, 750, 900, 1100, 1300])
        for M, col, lab in ((S.M0, BLUE, "blend (default)"), (S.M_near, ORANGE, "two-ray alone"), (S.M_far, AQUA, "P.1812 alone")):
            r = M.resid[m]
            xs, ys = [], []
            for a, b in zip(edges[:-1], edges[1:]):
                s = (d >= a) & (d < b) & np.isfinite(r)
                if s.sum() >= 5:
                    xs.append(math.sqrt(a * b))
                    ys.append(np.median(r[s]))
            ax.plot(xs, ys, "-o", color=col, lw=2, ms=4, label=lab)
        ax.scatter(d, S.M0.resid[m], s=4, color=BLUE, alpha=0.15, lw=0)
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.axvspan(C.BLEND_START_M, C.BLEND_END_M, color="#f0f0f0", zorder=0)
        ax.set_xscale("log")
        ax.set_ylim(-25, 20)
        ax.set_xlabel("Ground distance (m), log scale; shaded: the blend", color=TEXT, fontsize=9)
        ax.set_title(grp, color=TEXT, fontsize=10)
        _style(ax)
    axes[0].set_ylabel("Residual (dB); lines: median per bin", color=TEXT, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def null(S, R, path: Path):
    import matplotlib.pyplot as plt
    prof = R["step2"]["profile"]
    rows = R["step2"]["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    for setname, col in (("survey A", BLUE), ("survey B", ORANGE), ("collar", AQUA), ("Ponui", YELLOW)):
        rr = [r for r in prof if r["set"] == setname and math.isfinite(r["F_db"])]
        ax.plot([r["F_db"] for r in rr], [r["loss_minus_min"] for r in rr], "-", color=col, lw=2, label=setname)
    ax.set_xlabel("Null filled to F dB below the peak", color=TEXT, fontsize=9)
    ax.set_ylabel("Robust loss minus its minimum", color=TEXT, fontsize=9)
    ax.set_ylim(0, 40)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    ax = axes[1]
    for setname, col in (("survey A", BLUE), ("survey B", ORANGE), ("collar", AQUA)):
        for key, ls in (("median_60_75_deg_db", "-"), ("median_75_85_deg_db", "--")):
            rr = [r for r in rows if r["set"] == setname and math.isfinite(r["F_db"])]
            ax.plot([r["F_db"] for r in rr], [r[key] for r in rr], ls, color=col, lw=2,
                    label=f"{setname}, {'60-75' if '60' in key else '75-85'} deg")
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xlabel("Null filled to F dB below the peak", color=TEXT, fontsize=9)
    ax.set_ylabel("Median residual at steep elevation (dB)", color=TEXT, fontsize=9)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def height(S, R, path: Path):
    import matplotlib.pyplot as plt
    sv = R["step4"]["semivariogram"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for setname, col in (("surveys", BLUE), ("range line", ORANGE)):
        for kind, ls in (("same vertical segment, raw", "-"), ("same vertical segment, trend removed", "--")):
            rr = [r for r in sv if r["set"] == setname and r["pairs"] == kind and r["n_pairs"] >= 50]
            ax.plot([0.5 * (r["dh_lo_m"] + r["dh_hi_m"]) for r in rr], [r["semivariogram_db2"] for r in rr], ls + "o",
                    color=col, lw=2, ms=4, label=f"{setname}, {'raw' if 'raw' in kind else 'trend removed'}")
    ax.set_xlabel("Height difference of the pair (m); pairs under 5 m apart horizontally", color=TEXT, fontsize=9)
    ax.set_ylabel("Semivariogram (dB$^2$)", color=TEXT, fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ranking(S, R, path: Path):
    import matplotlib.pyplot as plt
    rows = R["step7"]["rows"]
    finds = [("F1_excess_deep_share", "Excess deep-fade share\n(percentage points)", 100.0),
             ("F2a_slope_shortfall", "Slope shortfall from 1", 1.0),
             ("F2b_share_heard_psnr_below_6", "Heard at predicted SNR < 6 dB\n(percent of heard)", 100.0),
             ("F3_median_residual_60_90_db", "Median residual at 60-90 deg\n(dB)", 1.0)]
    causes = "abcdefg"
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, (k, lab, sc) in zip(axes, finds):
        vals, lo, hi = [], [], []
        for c in causes:
            r = [x for x in rows if x["cause"] == c and x["finding"] == k][0]
            v = r.get("alone")
            vals.append(sc * v if v is not None and math.isfinite(v) else np.nan)
            l, h = r.get("alone_lo"), r.get("alone_hi")
            lo.append(sc * l if l is not None and h is not None and math.isfinite(l) else np.nan)
            hi.append(sc * h if h is not None and math.isfinite(h) else np.nan)
        y = np.arange(len(causes))
        ax.barh(y, np.nan_to_num(vals), color=BLUE, height=0.6)
        for yi, l, h in zip(y, lo, hi):
            if math.isfinite(l) and math.isfinite(h):
                ax.plot([l, h], [yi, yi], color=TEXT, lw=1)
        base = [x for x in rows if x["finding"] == k][0]["baseline"] * sc
        ax.axvline(0, color=TEXT2, lw=0.8)
        ax.set_title(f"{lab}\nbaseline {base:.2f}", color=TEXT, fontsize=9)
        _style(ax)
    axes[0].set_yticks(np.arange(len(causes)))
    axes[0].set_yticklabels([f"({c})" for c in causes])
    axes[0].invert_yaxis()
    fig.suptitle("How much of each finding each cause accounts for alone (bars), 95% block bootstrap (lines)", color=TEXT, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw(S, R, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    out.mkdir(parents=True, exist_ok=True)
    where(S, R, out / "where.png")
    distance(S, R, out / "distance.png")
    null(S, R, out / "null.png")
    height(S, R, out / "height.png")
    ranking(S, R, out / "ranking.png")
