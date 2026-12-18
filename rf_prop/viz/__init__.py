"""Viewing signal volumes and sections: the offline browser page and figures for papers. Task w2-3.

- `core`: the computations both share (column interpolation between height references, shaded
  relief, color ranges, grid comparison, positions of measured pulses on the volume's grid).
- `page`: builds the single self-contained HTML viewer.
- `basemap`: the backgrounds under the signal (hillshade, site imagery) and their 3D drape (task rp1-3).
- `figures`: matplotlib figures (PNG and PDF).
- `cli`: the `rf-prop view` and `rf-prop figures` subcommands.
"""
