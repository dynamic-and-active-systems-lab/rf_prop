"""Static figures for papers, from volume and section files. Task w2-3.

Matplotlib, drawn on Figure objects directly (no pyplot, no display needed). Each figure is
saved as PNG and PDF. Color scales and default color ranges are the viewer's (core.py), so a
figure and the page show the same colors for the same power.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr
from matplotlib.figure import Figure

from . import core

POWER_LABEL = "received power (dBm at the receiver input)"
GROUND_COLOR = "#8c6d46"
CLUTTER_COLOR = (27 / 255, 120 / 255, 55 / 255, 0.55)
# Okabe and Ito, "Color Universal Design" (2008), as in the viewer.
OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]


def _save(fig: Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "pdf"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        paths.append(p)
    return paths


def _tag_label(ds: xr.Dataset, tag) -> str:
    return "strongest of all tags" if tag == "strongest" else f"tag {tag if isinstance(tag, str) else ds['tag_id'].values[tag]}"


def _synthetic_mark(fig: Figure, ds: xr.Dataset) -> None:
    if core.is_synthetic(ds):
        fig.text(0.5, 0.5, "SYNTHETIC", transform=fig.transFigure, ha="center", va="center", fontsize=60,
                 color="#b00000", alpha=0.25, rotation=25, weight="bold")


def overhead_figure(ds: xr.Dataset, height_agl_m: float | None = None, tag="strongest") -> Figure:
    """Power at one stored height above the ground, over shaded relief, tags marked."""
    h = core.level_values(ds)  # heights above ground, or altitudes for a file on altitude levels
    height_agl_m = float(h[0] if height_agl_m is None else h[np.argmin(np.abs(h - height_agl_m))])
    p = core.overhead_slice(ds, core.native_reference(ds), height_agl_m, tag=tag)
    e, n = np.asarray(ds["east_m"].values, float), np.asarray(ds["north_m"].values, float)
    relief = core.hillshade(ds["ground_amsl_m"].values, e, n)
    lo, hi = core.power_range_dbm(ds["received_power_dbm"].values)
    fig = Figure(figsize=(6.4, 5.6))
    ax = fig.add_subplot()
    ext = (e[0] - (e[1] - e[0]) / 2, e[-1] + (e[1] - e[0]) / 2, n[0] - (n[1] - n[0]) / 2, n[-1] + (n[1] - n[0]) / 2) if e.size > 1 and n.size > 1 else None
    ax.imshow(relief, origin="lower", extent=ext, cmap="Greys_r", vmin=np.nanmin(relief) - 0.15 * np.ptp(relief[np.isfinite(relief)]),
              vmax=np.nanmax(relief), interpolation="nearest")
    im = ax.imshow(np.ma.masked_invalid(p), origin="lower", extent=ext, cmap=core.POWER_COLORSCALE, vmin=lo, vmax=hi,
                   alpha=0.78, interpolation="nearest")
    cs = ax.contour(e, n, ds["ground_amsl_m"].values, levels=10, colors=[(0.24, 0.16, 0.08, 0.5)], linewidths=0.6)
    ax.clabel(cs, fontsize=6, fmt="%.0f m")
    ax.plot(ds["tag_east_m"].values, ds["tag_north_m"].values, "*", ms=13, mfc="white", mec="black")
    for i, t in enumerate(ds["tag_id"].values):
        ax.annotate(str(t), (float(ds["tag_east_m"].values[i]), float(ds["tag_north_m"].values[i])),
                    xytext=(6, 6), textcoords="offset points", fontsize=9)
    ax.set_xlabel("east of the site reference point (m)")
    ax.set_ylabel("north of the site reference point (m)")
    ax.set_aspect("equal")
    where = ("m above sea level" if core.is_altitude(ds) else "m above the ground below the drone")
    ax.set_title(f"{_tag_label(ds, tag)}, {height_agl_m:g} {where}", fontsize=10)
    fig.colorbar(im, ax=ax, label=POWER_LABEL, shrink=0.85)
    _synthetic_mark(fig, ds)
    return fig


def vertical_figure(ds: xr.Dataset, axis: str = "east", index: int | None = None, tag="strongest") -> Figure:
    """Height above sea level against east (or north) along one grid row (column), with the
    ground beneath. By default the row or column through the first tag."""
    if index is None:
        coord = "north_m" if axis == "east" else "east_m"
        tag_pos = float(ds["tag_north_m" if axis == "east" else "tag_east_m"].values[0])
        index = int(np.argmin(np.abs(np.asarray(ds[coord].values, float) - tag_pos)))
    dist, z, v, ground = core.vertical_slice(ds, axis, index, tag=tag)
    lo, hi = core.power_range_dbm(ds["received_power_dbm"].values)
    fig = Figure(figsize=(7.5, 3.8))
    ax = fig.add_subplot()
    im = ax.pcolormesh(dist, z, np.ma.masked_invalid(v), cmap=core.POWER_COLORSCALE, vmin=lo, vmax=hi, shading="nearest")
    base = np.nanmin(ground) - 0.08 * (z[-1] - np.nanmin(ground))
    ax.fill_between(dist, base, ground, color=GROUND_COLOR, lw=0.8, edgecolor="#3b2a14")
    other = "north" if axis == "east" else "east"
    at = float(ds[f"{other}_m"].values[index])
    tag_off = np.asarray(ds[f"tag_{other}_m"].values, float) - at
    spacing = float(np.max(np.abs(np.diff(ds[f"{other}_m"].values)))) if ds.sizes[other] > 1 else 1.0
    for i in np.flatnonzero(np.abs(tag_off) <= spacing / 2):
        ax.plot(float(ds[f"tag_{axis}_m"].values[i]), float(core.tag_amsl_m(ds)[i]), "*", ms=12, mfc="white", mec="black")
    ax.set_ylim(base, z[-1])
    ax.set_xlim(dist[0], dist[-1])
    ax.set_xlabel(f"{axis} of the site reference point (m)")
    ax.set_ylabel("height above sea level (m)")
    ax.set_title(f"{_tag_label(ds, tag)}, vertical slice at {at:.0f} m {other}", fontsize=10)
    fig.colorbar(im, ax=ax, label=POWER_LABEL)
    _synthetic_mark(fig, ds)
    return fig


def section_figure(sec: xr.Dataset) -> Figure:
    """Power against distance for each height, over the terrain profile with its clutter and the
    straight line from the start of the line to the drone at its far end, lowest and highest height."""
    along = np.asarray(sec["along_m"].values, float)
    hs = core.level_values(sec)
    alt = core.is_altitude(sec)
    p = np.asarray(sec["received_power_dbm"].values, float)
    ground = np.asarray(sec["ground_amsl_m"].values, float)
    path = (lambda k: np.full(ground.shape, hs[k])) if alt else (lambda k: ground + hs[k])  # the drone's level along the line
    clutter = ground + np.asarray(sec["clutter_height_m"].values, float)
    fig = Figure(figsize=(7.5, 6.0))
    ax1, ax2 = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    for k, h in enumerate(hs):
        ax1.plot(along, p[k], color=OKABE_ITO[k % 8], ls="-" if k < 8 else ":", lw=1.6, label=f"{h:g} m")
    ax1.set_ylabel(POWER_LABEL)
    ax1.legend(title="drone altitude above sea level" if alt else "drone height above ground", fontsize=8, title_fontsize=8, ncol=2)
    ax1.grid(alpha=0.3)
    ax1.set_title(f"Cross-section, tag {sec.attrs.get('tag_id', '')}", fontsize=10)
    top = float(np.nanmax(path(hs.size - 1)))
    base = np.nanmin(ground) - 0.1 * (top - np.nanmin(ground))
    ax2.fill_between(along, base, ground, color=GROUND_COLOR, edgecolor="#3b2a14", lw=0.8, label="ground")
    ax2.fill_between(along, ground, clutter, color=CLUTTER_COLOR, lw=0, label="clutter (trees, buildings)")
    for k in sorted({0, hs.size - 1}):
        ax2.plot(along, path(k), ls=":", color=OKABE_ITO[k % 8], lw=1)
        ax2.plot([along[0], along[-1]], [ground[0], path(k)[-1]], color="#d00000", lw=1.2,
                 label="straight line, start to drone" if k == 0 else None)
    ax2.set_ylim(base, top + 0.05 * (top - base))
    ax2.set_xlim(along[0], along[-1])
    ax2.set_xlabel("distance along the section from its start (m)")
    ax2.set_ylabel("height above sea level (m)")
    ax2.legend(fontsize=8, loc="upper left")
    _synthetic_mark(fig, sec)
    return fig


def write_figures(path: str | Path, out_dir: str | Path, *, tag="strongest", height_agl_m: float | None = None) -> list[Path]:
    """Write the figures for one file: overhead and two vertical slices for a volume, the
    cross-section for a section. Returns the paths written."""
    from ..io import signal_files

    path, out_dir = Path(path), Path(out_dir)
    ds = signal_files.read(path)
    stem = path.stem
    written = []
    if ds.attrs["uavrt_sim_schema"] == signal_files.VOLUME_SCHEMA:
        written += _save(overhead_figure(ds, height_agl_m, tag), out_dir, f"{stem}_overhead")
        written += _save(vertical_figure(ds, "east", tag=tag), out_dir, f"{stem}_vertical_east")
        written += _save(vertical_figure(ds, "north", tag=tag), out_dir, f"{stem}_vertical_north")
    else:
        written += _save(section_figure(ds), out_dir, f"{stem}_section")
    return written
