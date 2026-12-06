"""Signal volumes, cross-sections and map exports. Owned by task w2-1.

- volume.py: evaluates the link model (models/link.py) on a grid around the tags, or along a
  line from one tag, and returns datasets in the layout of io/signal_files.py.
- prefetch.py: downloads everything a site needs and proves it opens with the network off.
- export.py: GeoTIFF and KMZ slices of a volume file.
- cli.py: the prefetch, volume, section and export subcommands of `uavrt-sim`.
"""
