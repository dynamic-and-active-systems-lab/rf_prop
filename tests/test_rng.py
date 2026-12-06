import numpy as np
import pytest

from uavrt_sim.models.rng import stream


def test_same_seed_and_name_repeat():
    assert np.array_equal(stream(7, "noise").normal(size=5), stream(7, "noise").normal(size=5))


def test_streams_differ_by_name_and_seed():
    a = stream(7, "noise").normal(size=5)
    assert not np.array_equal(a, stream(7, "fast_fading").normal(size=5))
    assert not np.array_equal(a, stream(8, "noise").normal(size=5))


def test_known_value_is_stable_across_machines():
    # If this changes, every saved trial stops reproducing. Do not update it casually.
    first = int(stream(12345, "noise").integers(0, 2**31))
    assert first == FIRST_DRAW


@pytest.mark.parametrize("bad", [-1, 1.5, "1"])
def test_bad_seed(bad):
    with pytest.raises(ValueError):
        stream(bad, "noise")


FIRST_DRAW = 812326722  # recorded 2026-12-05 with numpy 2.5 (PCG64)
