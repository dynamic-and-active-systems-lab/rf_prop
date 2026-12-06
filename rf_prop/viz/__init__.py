"""Viewing signal volumes and sections: the offline browser page and figures for papers. Task w2-3.

- `core`: the computations both share (column interpolation between height references, shaded
  relief, color ranges, grid comparison, positions of measured pulses on the volume's grid).
- `page`: builds the single self-contained HTML viewer.
- `figures`: matplotlib figures (PNG and PDF).
- `cli`: the `uavrt-sim view` and `uavrt-sim figures` subcommands.
"""
