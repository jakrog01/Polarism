"""Regression tests for one-cell absorbing boundaries."""
from __future__ import annotations

import numpy as np
import pytest
from types import SimpleNamespace

from polarism.boundary_conditions.absorption.absorption_strategy import create_absorption_profile
from polarism.boundary_conditions.absorption.create_absorption_strategy import create_absorption_strategy
from polarism.compute_engine import compute_engine
from polarism.config.simulation_parameters import BoundaryConditionParameters, PhysicsConstants


@pytest.mark.parametrize("profile_type", ["sin2", "parabolic"])
@pytest.mark.parametrize("shape", [(8,), (8, 8)])
def test_one_cell_width_reaches_boundary_maximum(shape, profile_type):
    compute_engine.xp = np
    cfg = BoundaryConditionParameters(mask_width_percent=0.125, profile_type=profile_type)
    profile = create_absorption_profile(shape, cfg)
    assert profile.shape == shape
    assert np.max(profile) == pytest.approx(1.0)
    assert profile[(0,) * len(shape)] == pytest.approx(1.0)
    assert profile[tuple(size // 2 for size in shape)] == 0.0
    assert np.count_nonzero(profile) > 0


@pytest.mark.parametrize("profile_type", ["sin2", "parabolic"])
def test_wider_ramp_is_monotone_toward_outer_cell(profile_type):
    compute_engine.xp = np
    cfg = BoundaryConditionParameters(mask_width_percent=0.375, profile_type=profile_type)
    profile = create_absorption_profile((8,), cfg)
    np.testing.assert_array_equal(profile, profile[::-1])
    assert np.all(np.diff(profile[:3]) < 0)
    assert profile[0] == pytest.approx(1.0)
    assert profile[3] == 0.0


@pytest.mark.parametrize("absorption", ["cap", "mask"])
@pytest.mark.parametrize("shape", [(8,), (8, 8)])
def test_one_cell_cap_and_mask_attenuate_boundary(shape, absorption):
    compute_engine.xp = np
    cfg = BoundaryConditionParameters(
        absorption=absorption, mask_width_percent=0.125, strength=2.0,
    )
    strategy = create_absorption_strategy(SimpleNamespace(shape=shape), cfg, PhysicsConstants())
    edge = (0,) * len(shape)
    center = tuple(size // 2 for size in shape)
    if absorption == "cap":
        potential = strategy.get_potential_distribution()
        assert potential[edge].imag < 0.0
        assert potential[center] == 0.0
    else:
        strategy.set_time_step(0.1)
        damped = strategy.apply_absorption(np.ones(shape, dtype=complex))
        assert abs(damped[edge]) < 1.0
        assert damped[center] == 1.0
