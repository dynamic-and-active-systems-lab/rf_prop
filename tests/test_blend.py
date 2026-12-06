import numpy as np
import pytest

from uavrt_sim.models.blend import blend_loss_db, blend_weight


def test_weight_ends_and_middle():
    w = blend_weight([0, 250, 375, 500, 1000], 250, 500)
    assert np.allclose(w, [0, 0, 0.5, 1, 1])


def test_no_jump_in_level_or_slope():
    # Two losses with different slopes; the blend must be smooth across the band edges.
    d = np.linspace(100, 700, 60001)
    near = 40 * np.log10(d)
    far = 30 * np.log10(d) + 25
    loss, _ = blend_loss_db(near, far, d, 250, 500)
    step = np.diff(loss)
    slope = step / np.diff(d)
    assert np.max(np.abs(np.diff(step))) < 1e-5  # no kink anywhere
    assert np.all(np.isfinite(slope))


def test_nan_ignored_where_weight_is_exact():
    loss, w = blend_loss_db([100.0, 100.0], [np.nan, 90.0], [100, 900], 250, 500)
    assert np.allclose(loss, [100.0, 90.0])


@pytest.mark.parametrize("start,end", [(500, 250), (-1, 10), (10, 10)])
def test_bad_band(start, end):
    with pytest.raises(ValueError):
        blend_weight(1.0, start, end)
