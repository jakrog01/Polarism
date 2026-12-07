"""Regressions for laser configuration and batched pump evaluation."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from polarism.compute_engine import compute_engine
from polarism.config.simulation_parameters import LaserParameters
from polarism.config.validation import ConfigValidationError, validate_config
from polarism.laser.continuous_gaussian import ContinuousGaussian
from polarism.laser.laser_factory import LaserFactory
from polarism.laser.pulse_gaussian import PulseGaussian
from polarism.laser.pump_field import BatchedPumpField, PumpField, evaluate_pump
from polarism.laser.uniform_laser import UniformLaser
from tests.unit.conftest import small_config


def _grid(ndim):
    x = np.linspace(-2.0, 2.0, 5)
    if ndim == 1:
        return SimpleNamespace(X=x, Y=np.zeros_like(x), ndim=1)
    X, Y = np.meshgrid(x, x)
    return SimpleNamespace(X=X, Y=Y, ndim=2)


@pytest.mark.parametrize("ndim", [1, 2])
def test_identical_batch_shape_dtype_and_components(ndim):
    compute_engine.xp = np
    grid = _grid(ndim)
    lasers = [[UniformLaser(LaserParameters(laser_type="uniform", P0=2.0), grid.X, grid.Y, "single")]
              for _ in range(3)]
    pump = BatchedPumpField(lasers, grid, "single")
    pump.capture_components = True
    result = pump(0.0)
    assert result.shape == (3, 1, *grid.X.shape)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, np.full_like(result, 2.0))
    assert len(pump.last_components) == 1
    assert pump.last_components[0].shape == result.shape
    assert pump.last_components[0].dtype == np.float32
    np.testing.assert_array_equal(evaluate_pump(pump, 0.0), result)


def test_single_precision_casts_numpy_scalar_coefficient():
    compute_engine.xp = np
    grid = _grid(1)
    laser = UniformLaser(LaserParameters(laser_type="uniform", P0=np.float64(0.3)), grid.X, grid.Y, "single")
    assert laser.get_power(grid.X, grid.Y, 0.0).dtype == np.float32
    assert PumpField([laser], grid, "single")(0.0).dtype == np.float32


@pytest.mark.parametrize("later", [None, 0.5, 2.0])
@pytest.mark.parametrize("definition", ["peak_amplitude", "pulse_energy"])
def test_pulse_first_is_p0_and_later_is_pmax(later, definition):
    compute_engine.xp = np
    grid = _grid(1)
    config = LaserParameters(laser_type="pulse-gaussian", power_definition=definition, P0=1.0, Pmax=later,
                             sigma_time=0.1, pulse_separation=1.0, n_pulses=2)
    laser = PulseGaussian(config, grid.X, grid.Y)
    expected = 1.0 if later is None else later
    assert laser.Pmax == expected
    temporal = laser.temporal_integral if definition == "pulse_energy" else 1.0
    spatial = laser.spatial_integral if definition == "pulse_energy" else 1.0
    assert laser.peak_amplitude_at_center == pytest.approx(1.0 / (spatial * temporal))
    assert laser.power_coefficient(laser.phase) == pytest.approx(1.0 / temporal)
    assert laser.power_coefficient(laser.phase + 1.0) == pytest.approx(expected / temporal)
    batch = PulseGaussian.batch_power_coefficient([laser], [laser.phase, laser.phase + 1.0])
    np.testing.assert_allclose(batch[:, 0], [1.0 / temporal, expected / temporal])


def test_unequal_member_laser_counts_keep_shape_and_values():
    compute_engine.xp = np
    grid = _grid(1)
    first = UniformLaser(LaserParameters(laser_type="uniform", P0=1.0), grid.X, grid.Y)
    second = UniformLaser(LaserParameters(laser_type="uniform", P0=2.0), grid.X, grid.Y)
    result = BatchedPumpField([[first], [first, second]], grid, "double")(0.0)
    assert result.shape == (2, 1, *grid.X.shape)
    np.testing.assert_array_equal(result[:, 0, 0], [1.0, 3.0])


def test_subclass_temporal_hook_used_in_batched_non_numpy_path():
    compute_engine.xp = np
    grid = _grid(1)

    class Modulated(ContinuousGaussian):
        def _P_time(self, t):
            return 0.5

    class NumpyProxy:
        def __getattr__(self, name):
            return getattr(np, name)

    members = [[Modulated(LaserParameters(laser_type="continuous-gaussian", P0=power),
                          grid.X, grid.Y)] for power in (1.0, 2.0)]
    pump = BatchedPumpField(members, grid, "double")
    pump.xp = NumpyProxy()
    pump._terms = pump._build_terms()
    result = pump(0.0)
    np.testing.assert_allclose(result[:, 0, 2], [0.5, 1.0])


def test_plugin_state_does_not_merge_batch_coefficients():
    compute_engine.xp = np
    grid = _grid(1)

    class Modulated(UniformLaser):
        def __init__(self, config, X, Y):
            super().__init__(config, X, Y)
            self.levels = config.extra["levels"]

        def _P_time(self, t):
            return self.levels[0]

    members = [[Modulated(LaserParameters(laser_type="uniform", P0=1.0,
                                         extra={"levels": [level]}), grid.X, grid.Y)]
               for level in (0.25, 0.75)]
    result = BatchedPumpField(members, grid, "double")(0.0)
    np.testing.assert_allclose(result[:, 0, 0], [0.25, 0.75])


def test_power_coefficient_evaluated_once_per_call():
    compute_engine.xp = np
    grid = _grid(1)

    class Counted(UniformLaser):
        calls = 0

        def power_coefficient(self, t):
            self.calls += 1
            return super().power_coefficient(t)

    laser = Counted(LaserParameters(laser_type="uniform"), grid.X, grid.Y)
    pump = PumpField([laser], grid, "double")
    pump(0.0)
    evaluate_pump(pump, 0.1)
    assert laser.calls == 2


@pytest.mark.parametrize("contents", ["", "- laser_type: uniform\n", "laser: []\n", "lasers: {}\n"])
def test_malformed_multiple_yaml_is_config_error(tmp_path, contents):
    compute_engine.xp = np
    path = tmp_path / "lasers.yaml"
    path.write_text(contents)
    grid = _grid(1)
    with pytest.raises(ConfigValidationError, match="lasers") as exc:
        LaserFactory.create_laser(LaserParameters(mode="multiple", config_file=str(path)), grid.X, grid.Y)
    assert str(path) in str(exc.value)


@pytest.mark.parametrize("entry", [
    "laser_type: uniform\n    sigma_spce: 2.0",
    "laser_type: uniform\n    circular_polarization: 0.5",
    "laser_type: uniform\n    Pmax: 2.0",
    "laser_type: uniform\n    extra: {foo: 1}",
])
def test_multiple_entry_typo_or_no_effect_field_is_rejected(tmp_path, entry):
    compute_engine.xp = np
    path = tmp_path / "lasers.yaml"
    path.write_text("lasers:\n  - " + entry + "\n")
    grid = _grid(1)
    with pytest.raises(ConfigValidationError, match="entry 0"):
        LaserFactory.create_laser(LaserParameters(mode="multiple", config_file=str(path)), grid.X, grid.Y)


def test_out_of_range_entry_override_is_rejected(tmp_path):
    compute_engine.xp = np
    path = tmp_path / "lasers.yaml"
    path.write_text("lasers:\n  - laser_type: uniform\n")
    grid = _grid(1)
    config = LaserParameters(mode="multiple", config_file=str(path), entry_overrides={2: {"P0": 3.0}})
    with pytest.raises(ConfigValidationError, match="out of range"):
        LaserFactory.create_laser(config, grid.X, grid.Y)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True])
def test_pmax_optional_but_present_value_must_be_finite(value):
    config = small_config(laser__laser_type="pulse-gaussian")
    config.laser.Pmax = value
    with pytest.raises(ConfigValidationError, match="laser.Pmax"):
        validate_config(config)
