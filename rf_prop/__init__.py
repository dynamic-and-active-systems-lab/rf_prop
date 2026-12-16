"""The shared model library. Every physical model lives here exactly once.

Ownership of each module is listed in docs/INTERFACES.md.
"""

from importlib import metadata as _metadata

try:
    __version__ = _metadata.version("rf_prop")  # the installed package's version (pyproject.toml)
except _metadata.PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "unknown"
