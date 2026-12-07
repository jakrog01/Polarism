"""Regression tests for pulse normalization and laser entry validation."""
from __future__ import annotations

import numpy as np
import pytest

from polarism.compute_engine import compute_engine
from polarism.config.simulation_parameters import LaserParameters
from polarism.config.validation import ConfigValidationError, validate_config
from polarism.laser.laser_factory import LaserFactory
from polarism.laser.pulse_gaussian import PulseGaussian
from tests.unit.conftest import small_config


@pytest.mark.parametrize("ndim", [1, 2])
def test_pulse_energy_uses_spatial_cell_volume(ndim):
    compute_engine.xp = np
    x = np.linspace(-4.0, 4.0, 41)
    if ndim == 1:
        X = x
        Y = np.zeros_like(x)
        cell_volume = x[1] - x[0]
    else:
        y = np.linspace(-3.0, 3.0, 31)
        X, Y = np.meshgrid(x, y)
        cell_volume = (x[1] - x[0]) * (y[1] - y[0])
    cfg = LaserParameters(
        laser_type="pulse-gaussian", power_definition="pulse_energy",
        P0=1.7, Pmax=1.7, n_pulses=1, sigma_space=1.2,
        sigma_time=0.1, pulse_separation=0.5,
    )
    laser = PulseGaussian(cfg, X, Y)
    times = np.linspace(0.0, 0.6, 3001)
    temporal = np.array([laser.power_coefficient(t) for t in times])
    energy = np.trapezoid(temporal, times) * np.sum(laser._spatial_envelope) * cell_volume
    assert energy == pytest.approx(cfg.P0, rel=2e-4)


def test_overlapping_pulses_add_in_scalar_and_batch_paths():
    compute_engine.xp = np
    X = np.linspace(-3.0, 3.0, 31)
    Y = np.zeros_like(X)
    base = dict(
        laser_type="pulse-gaussian", power_definition="pulse_energy",
        P0=1.0, Pmax=1.0, sigma_space=1.0, sigma_time=0.1,
        cutoff_sigma=3.0, pulse_separation=0.1,
    )
    single = PulseGaussian(LaserParameters(**base, n_pulses=1), X, Y)
    double = PulseGaussian(LaserParameters(**base, n_pulses=2), X, Y)
    times = np.linspace(0.0, 0.7, 3501)
    single_coefficients = np.array([single.power_coefficient(t) for t in times])
    double_coefficients = np.array([double.power_coefficient(t) for t in times])
    single_energy = np.trapezoid(single_coefficients, times) * np.sum(single._spatial_envelope) * (X[1] - X[0])
    double_energy = np.trapezoid(double_coefficients, times) * np.sum(double._spatial_envelope) * (X[1] - X[0])
    assert single_energy == pytest.approx(1.0, rel=2e-4)
    assert double_energy == pytest.approx(2.0, rel=2e-4)
    assert double.power_coefficient(0.35) > single.power_coefficient(0.35)
    batch = PulseGaussian.batch_power_coefficient([single, double], times)
    np.testing.assert_allclose(batch[:, 0], single_coefficients)
    np.testing.assert_allclose(batch[:, 1], double_coefficients)


@pytest.mark.parametrize("separation", [0.0, -0.1, float("nan"), float("inf")])
@pytest.mark.parametrize("n_pulses", [0, 1, 2])
def test_pulse_separation_must_be_finite_and_positive(separation, n_pulses):
    cfg = small_config(laser__laser_type="pulse-gaussian")
    cfg.laser.pulse_separation = separation
    cfg.laser.n_pulses = n_pulses
    with pytest.raises(ConfigValidationError, match="laser.pulse_separation"):
        validate_config(cfg)


@pytest.mark.parametrize("override", [False, True])
def test_multiple_laser_entry_validates_resolved_sigma(tmp_path, override):
    compute_engine.xp = np
    path = tmp_path / "lasers.yaml"
    sigma = 1.0 if override else 0.0
    path.write_text(f"lasers:\n  - laser_type: continuous-gaussian\n    sigma_space: {sigma}\n")
    cfg = LaserParameters(mode="multiple", config_file=str(path))
    if override:
        cfg.entry_overrides = {0: {"sigma_space": 0.0}}
    X = np.linspace(-2.0, 2.0, 9)
    with pytest.raises(ConfigValidationError) as exc:
        LaserFactory.create_laser(cfg, X, np.zeros_like(X))
    assert str(path) in str(exc.value)
    assert "entry 0" in str(exc.value)
    assert "sigma_space" in str(exc.value)


def test_multiple_profile_entry_checks_profile_parameters(tmp_path):
    compute_engine.xp = np
    path = tmp_path / "lasers.yaml"
    path.write_text("lasers:\n  - laser_type: profile\n    profile: {type: gaussian, sigma: 1.0}\n")
    cfg = LaserParameters(
        mode="multiple", config_file=str(path),
        entry_overrides={0: {"profile.sigma": 0.0}},
    )
    X = np.linspace(-2.0, 2.0, 9)
    with pytest.raises(ConfigValidationError) as exc:
        LaserFactory.create_laser(cfg, X, np.zeros_like(X))
    assert str(path) in str(exc.value)
    assert "entry 0" in str(exc.value)
    assert "sigma" in str(exc.value)
