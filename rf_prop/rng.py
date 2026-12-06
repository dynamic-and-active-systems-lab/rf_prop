"""Seeded random streams. Owned by the coordinator; implemented.

Every random draw in uavrt_sim comes from a named stream derived from the scenario's one seed.
Each stream is independent of the others and of the order in which they are created, so adding
or changing one component never reshuffles the draws in another.

Stream names in use are listed in docs/INTERFACES.md. Add a name there before using it.
"""

from __future__ import annotations

import zlib

import numpy as np


def stream(seed: int, name: str) -> np.random.Generator:
    """Return the random generator for one named stream of one seed.

    The same (seed, name) always gives the same sequence, on any machine.
    """
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    if not name:
        raise ValueError("stream name must be a non-empty string")
    key = zlib.crc32(name.encode("utf-8"))
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy=int(seed), spawn_key=(key,))))
