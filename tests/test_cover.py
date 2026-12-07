"""Tests for models/cover.py, the loss in the vegetation over a tag (ITU-R P.833-10). Owned by
the coordinator."""

import math

import numpy as np
import pytest

from uavrt_sim.models import cover
from uavrt_sim.models.scenario import TagCoverSpec

F_HZ = 173.705e6


def test_default_max_attenuation_is_p833_equation_2():
    # A_m = 1.37 f^0.42 with f in MHz (P.833-10 equation (2), St. Petersburg forest-parks).
    assert cover.default_max_attenuation_db(F_HZ) == pytest.approx(1.37 * 173.705 ** 0.42, rel=1e-12)
    assert 11.0 < cover.default_max_attenuation_db(F_HZ) < 13.0


def test_equation_1_by_hand():
    c = TagCoverSpec(canopy_height_m=10.0, specific_attenuation_db_per_m=0.1, max_attenuation_db=8.0)
    d = 10.0 / math.sin(math.radians(30.0))  # leaves through the top
    assert cover.cover_loss_db(c, F_HZ, 0.0, 30.0) == pytest.approx(8.0 * (1 - math.exp(-d * 0.1 / 8.0)), rel=1e-12)


def test_side_limit_and_saturation():
    bush = TagCoverSpec(canopy_height_m=2.0, extent_m=1.5)
    forest = TagCoverSpec(canopy_height_m=20.0)
    # At 5 degrees the path through a 2 m bush leaves by the side, after 1.5 / cos 5.
    assert cover.path_in_cover_m(bush, 0.0, 5.0) == pytest.approx(1.5 / math.cos(math.radians(5.0)))
    # Level or below, with no side limit, the path never leaves: the loss is A_m.
    assert cover.cover_loss_db(forest, F_HZ, 0.0, 0.0) == pytest.approx(cover.default_max_attenuation_db(F_HZ))
    assert cover.cover_loss_db(forest, F_HZ, 0.0, -10.0) == pytest.approx(cover.default_max_attenuation_db(F_HZ))


def test_monotonic_in_angle_and_zero_without_cover():
    c = TagCoverSpec(canopy_height_m=15.0)
    e = np.array([1.0, 5.0, 20.0, 45.0, 90.0])
    loss = cover.cover_loss_db(c, F_HZ, 0.05, e)
    assert np.all(np.diff(loss) < 0)
    assert np.all(loss > 0)
    assert cover.cover_loss_db(None, F_HZ, 0.05, 30.0) == 0.0
    assert np.all(cover.cover_loss_db(None, F_HZ, 0.05, e) == 0.0)
