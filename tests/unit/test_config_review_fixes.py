from __future__ import annotations

import copy
import math
import warnings

import numpy as np
import pytest

from polarism.config.batch_physics import BatchPhysics
from polarism.config.simulation_parameters import Config
from polarism.config.validation import ConfigValidationError, validate_config


@pytest.mark.parametrize("section,field", [
    ("grid", "lx"), ("physics", "hbar"), ("physics", "gamma_C"),
    ("solver", "dt"), ("solver", "total_time"),
    ("laser", "P0"), ("laser", "sigma_time"),
    ("boundary_condition", "strength"), ("potential", "w1"),
])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nonfinite_config_numbers_are_rejected(section, field, value):
    cfg = Config()
    setattr(getattr(cfg, section), field, value)
    with pytest.raises(ConfigValidationError, match=f"{section}.{field}"):
        validate_config(cfg)


@pytest.mark.parametrize("section,field,value", [
    ("grid", "nx", True), ("grid", "ny", 2.5),
    ("laser", "n_pulses", False), ("laser", "n_pulses", 1.5),
    ("result", "batch_size", True), ("result", "batch_size", 2.5),
])
def test_counts_reject_bool_and_fraction(section, field, value):
    cfg = Config()
    setattr(getattr(cfg, section), field, value)
    with pytest.raises(ConfigValidationError, match=f"{section}.{field}"):
        validate_config(cfg)


@pytest.mark.parametrize("yaml_text,field", [
    ("solver:\n  dt: 1e-3\n", "solver.dt"),
    ("physics:\n  gamma_C: 1e-3\n", "physics.gamma_C"),
    ("grid:\n  nx: '8'\n", "grid.nx"),
])
def test_yaml_numeric_strings_raise_config_error(tmp_path, yaml_text, field):
    source = tmp_path / "config.yaml"
    source.write_text(yaml_text, encoding="utf-8")
    with pytest.raises(ConfigValidationError, match=field):
        Config.from_yaml(source)


def test_numpy_scalars_follow_python_numeric_rules():
    cfg = Config()
    cfg.grid.ndim = np.int64(2)
    cfg.grid.nx = np.int64(8)
    cfg.physics.alpha_2 = np.float32(0)
    cfg.noise.seed = np.int64(5)
    cfg.initial_condition.charge = np.int64(1)
    cfg.result.view_member = np.int64(0)
    cfg.result.batch_size = np.int64(2)
    cfg.result.compression_level = np.int64(4)
    cfg.solver.dt = np.float32(0.001)
    cfg.sweep.memory_fraction = np.float32(0.5)
    validate_config(cfg)


def test_complex_polarization_yaml_round_trip_without_mutation(tmp_path):
    cfg = Config()
    cfg.drive.polarization = [1 + 1j, np.complex64(1 - 1j)]
    before = copy.deepcopy(cfg)
    validate_config(cfg)
    assert cfg == before
    output = tmp_path / "config.yaml"
    cfg.to_yaml(output)
    assert cfg == before
    loaded = Config.from_yaml(output)
    assert [complex(value) for value in loaded.drive.polarization] == cfg.drive.polarization


@pytest.mark.parametrize("name,values", [
    ("hbar", [0.0, 1.0]), ("m_eff", [-1.0, 1.0]),
    ("gamma_C", [-1.0, 1.0]), ("g_C", [-1.0, 1.0]),
    ("hbar", [math.nan, 1.0]),
])
def test_batch_physics_uses_scalar_sign_and_finiteness_rules(name, values):
    with pytest.raises(ValueError, match=name):
        BatchPhysics(Config().physics, {name: values}, np)


def test_batch_physics_rejects_bad_members_and_float32_overflow():
    physics = Config().physics
    for members in (0, True, 1.5):
        with pytest.raises(ValueError, match="members"):
            BatchPhysics(physics, {}, np, members=members)
    with pytest.raises(ValueError, match="members"):
        BatchPhysics(physics, {"hbar": [1.0, 2.0]}, np, members=3)
    with pytest.raises(ValueError, match="finite"):
        BatchPhysics(physics, {"hbar": [1e300]}, np, precision="single")
    batch = BatchPhysics(physics, {}, np, members=2)
    with pytest.raises(ValueError, match="batch size"):
        batch.check(np.zeros((3, 1, 4, 4)))


@pytest.mark.parametrize("section,field", [
    ("grid", "grid_type"), ("laser", "laser_type"),
    ("reservoir", "reservoir_type"), ("potential", "potential_type"),
    ("solver", "method"),
])
def test_unknown_registry_name_lists_choices(section, field):
    cfg = Config()
    setattr(getattr(cfg, section), field, "missing-component")
    with pytest.raises(ConfigValidationError, match="available:") as exc:
        validate_config(cfg)
    assert f"{section}.{field}" in str(exc.value)


@pytest.mark.parametrize("section,field,value", [
    ("compute_engine", "use_gpu", "false"),
    ("compute_engine", "gpu_device", -1),
    ("result", "save_results", "false"),
    ("result", "real_time_view", 1),
    ("result", "real_time_refresh_interval", 0),
    ("result", "output_directory", 4),
    ("grid", "extra", 3),
    ("laser", "mode", "multipel"),
    ("potential", "order", 0),
])
def test_unchecked_options_now_fail(section, field, value):
    cfg = Config()
    setattr(getattr(cfg, section), field, value)
    with pytest.raises(ConfigValidationError, match=f"{section}.{field}"):
        validate_config(cfg)


def test_unused_field_rules():
    cfg = Config()
    cfg.laser.laser_type = "uniform"
    cfg.laser.sigma_space = 0
    cfg.grid.ndim = 1
    cfg.drive.ky = 1
    validate_config(cfg)
    cfg.laser.power_definition = "pulse_energy"
    with pytest.raises(ConfigValidationError, match="power_definition"):
        validate_config(cfg)
    cfg.laser.power_definition = "peak_amplitude"
    validate_config(cfg)


@pytest.mark.parametrize("field,value", [
    ("formats", ("hdf5",)), ("save_hdf5", True), ("save_json", True),
    ("save_npy", True), ("save_psi", True),
])
def test_save_results_is_master_switch(field, value):
    cfg = Config()
    setattr(cfg.result, field, value)
    validate_config(cfg)


def test_save_every_without_saving_sets_animation_cadence():
    cfg = Config()
    cfg.result.animate = True
    cfg.result.save_every = 10 * cfg.solver.dt
    validate_config(cfg)


def test_pulse_spacing_required_for_single_and_unlimited_train():
    cfg = Config()
    for count in (0, 1):
        cfg.laser.n_pulses = count
        cfg.laser.pulse_separation = 0
        with pytest.raises(ConfigValidationError, match="pulse_separation"):
            validate_config(cfg)


def test_null_accumulator_start_is_zero():
    cfg = Config()
    cfg.result.accumulators = {"g2": {"start": None, "stop": 1.0}}
    validate_config(cfg)


def test_1d_stability_warning_uses_1d_limit():
    cfg = Config()
    cfg.grid.ndim = 1
    cfg.grid.nx = 16
    cfg.grid.lx = 16
    cfg.solver.dt = 0.45
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validate_config(cfg)
    assert not any("kinetic-term stability" in str(item.message) for item in caught)
