"""Regressions for boundary absorption edge cases and plugin capabilities."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from polarism.boundary_conditions.boundary_condition import BoundaryCondition
from polarism.boundary_conditions.absorption.absorption_cap_strategy import AbsorptionCapStrategy
from polarism.boundary_conditions.absorption.absorption_mask_strategy import AbsorptionMaskStrategy
from polarism.boundary_conditions.absorption.no_absorption_strategy import NoAbsorptionStrategy
from polarism.boundary_conditions.absorption.absorption_registry import available_absorptions
from polarism.boundary_conditions.absorption.absorption_strategy import create_absorption_profile
from polarism.compute_engine import compute_engine
from polarism.config.simulation_parameters import BoundaryConditionParameters, PhysicsConstants
from polarism.config.validation import ConfigValidationError, _validate_boundary


@pytest.mark.parametrize("profile_type", ["sin2", "parabolic"])
@pytest.mark.parametrize("shape", [(1, 8), (8, 1), (1, 1)])
def test_2d_profile_with_size_one_axis(shape, profile_type):
    compute_engine.xp = np
    cfg = BoundaryConditionParameters(mask_width_percent=0.25, profile_type=profile_type)
    profile = create_absorption_profile(shape, cfg)
    expected_x = create_absorption_profile((shape[1],), cfg)
    expected_y = create_absorption_profile((shape[0],), cfg)
    np.testing.assert_array_equal(profile, np.maximum(expected_y[:, None], expected_x[None, :]))
    assert profile.shape == shape


@pytest.mark.parametrize("profile_type", ["sin2", "parabolic"])
def test_2d_profile_combines_non_square_axis_ramps(profile_type):
    compute_engine.xp = np
    cfg = BoundaryConditionParameters(mask_width_percent=0.2, profile_type=profile_type)
    profile = create_absorption_profile((10, 20), cfg)
    x = create_absorption_profile((20,), cfg)
    y = create_absorption_profile((10,), cfg)
    np.testing.assert_array_equal(profile, np.maximum(y[:, None], x[None, :]))
    assert profile[0, 0] == pytest.approx(1.0)
    assert profile[5, 10] == 0.0
    assert np.count_nonzero(x) == 8
    assert np.count_nonzero(y) == 4


def test_mask_reuse_preserves_float64_source_after_complex64():
    compute_engine.xp = np
    cfg = BoundaryConditionParameters(absorption="mask", strength=1.0, mask_width_percent=0.2)
    strategy = AbsorptionMaskStrategy(SimpleNamespace(shape=(20,)), cfg)
    strategy.set_time_step(0.123456789)
    source = strategy.mask.copy()
    single = strategy.apply_absorption(np.ones(20, dtype=np.complex64))
    double = strategy.apply_absorption(np.ones(20, dtype=np.complex128))
    assert single.dtype == np.complex64
    assert double.dtype == np.complex128
    np.testing.assert_array_equal(strategy.mask, source)
    np.testing.assert_array_equal(double.real, source)


def test_mask_rebuild_discards_casts_from_previous_time_step():
    compute_engine.xp = np
    cfg = BoundaryConditionParameters(absorption="mask", strength=2.0)
    strategy = AbsorptionMaskStrategy(SimpleNamespace(shape=(20,)), cfg)
    strategy.set_time_step(0.1)
    first = strategy.apply_absorption(np.ones(20, dtype=np.complex64))
    strategy.set_time_step(0.2)
    second = strategy.apply_absorption(np.ones(20, dtype=np.complex64))
    assert second.dtype == np.complex64
    assert second[0].real < first[0].real
    np.testing.assert_array_equal(second.real, strategy.mask.astype(np.float32))


def test_cap_subclass_uses_batched_hbar_under_another_name(monkeypatch):
    compute_engine.xp = np

    class CustomCap(AbsorptionCapStrategy):
        pass

    monkeypatch.setitem(available_absorptions, "custom-cap-review", CustomCap)
    grid = SimpleNamespace(shape=(8, 12), ndim=2)
    cfg = BoundaryConditionParameters(absorption="custom-cap-review", strength=2.5)
    boundary = BoundaryCondition(grid, cfg, PhysicsConstants(hbar=0.6), 0.01,
                                 batch_physics={"hbar": [0.4, 0.9]})
    profile = boundary.absorption.absorption_profile
    potential = boundary.before_step_action()
    assert potential.shape == (2, 1, 8, 12)
    for member, hbar in enumerate((0.4, 0.9)):
        np.testing.assert_allclose(potential[member, 0], -0.5j * hbar * cfg.strength * profile)


def test_profile_type_validation_follows_strategy_capability(monkeypatch):
    class CustomAbsorber(NoAbsorptionStrategy):
        pass

    monkeypatch.setitem(available_absorptions, "custom-profile-review", CustomAbsorber)
    for name in ("custom-profile-review", "no-absorption"):
        cfg = SimpleNamespace(boundary_condition=BoundaryConditionParameters(
            absorption=name, profile_type="plugin-specific"))
        _validate_boundary(cfg)
    for name in ("cap", "mask"):
        cfg = SimpleNamespace(boundary_condition=BoundaryConditionParameters(
            absorption=name, profile_type="plugin-specific"))
        with pytest.raises(ConfigValidationError, match="profile_type"):
            _validate_boundary(cfg)
