"""Matched truncated-Wigner noise for spatial absorption."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from polarism.boundary_conditions.absorption.create_absorption_strategy import create_absorption_strategy
from polarism.compute_engine import compute_engine, has_cuda_device
from polarism.config.simulation_parameters import ComputeEngineParameters
from polarism.noise.philox import counter_words, cuda_source, device_source, normal_pair, philox4x32
from polarism.noise.stochastic import NoiseApplier
from polarism.simulation_controller import SimulationController
from polarism.solver.rk4_cuda_solver import (
    _fused_noise_source, _tiled_wigner_source, build_kernel_source_1d,
    build_tiled_1d_kernel_source,
)
from polarism.solver.split_step_fft_cuda_solver import spinor_local_source
from tests.unit.conftest import small_config


def noise_config():
    """Return a quiet one-dimensional Wigner configuration."""
    cfg = small_config(grid__ndim=1)
    cfg.noise.initial = "none"
    cfg.noise.stochastic = "wigner"
    cfg.physics.g_C = cfg.physics.g_R = cfg.physics.g_I = 0.0
    cfg.physics.R = 0.0
    cfg.laser.P0 = 0.0
    cfg.reservoir.reservoir_type = "none"
    return cfg


@pytest.mark.parametrize("components", (1, 2))
def test_spatial_rate_variance_for_members_and_components(components):
    compute_engine.xp = np
    compute_engine.use_gpu = False
    cfg = noise_config()
    cfg.physics.gamma_C = 1.0
    cfg.physics.R = 0.3
    cfg.noise.stochastic_strength = 0.8
    other = deepcopy(cfg)
    other.noise.seed = 17
    other.noise.stochastic_strength = 1.6
    cells = 8192
    grid = SimpleNamespace(shape=(cells,), spacing=(0.5,))
    rate = np.repeat([0.0, 50.0], cells // 2)
    active = np.full((2, components, cells), 0.5)
    field = np.zeros((2, components, cells), dtype=np.complex128)
    NoiseApplier(cfg, grid, [cfg, other], rate).apply_arrays(field, active, 5)
    for member, strength in enumerate((0.8, 1.6)):
        for component in range(components):
            for group, extra in enumerate((0.0, 50.0)):
                sample = field[member, component, group * cells // 2:(group + 1) * cells // 2]
                expected = strength * (1.0 + extra + 0.3 * 0.5) * cfg.solver.dt
                assert np.mean(np.abs(sample) ** 2) == pytest.approx(expected, rel=0.07)


@pytest.mark.parametrize("precision", ("single", "double"))
def test_absent_and_zero_rate_match_original_philox_formula(precision):
    compute_engine.xp = np
    compute_engine.use_gpu = False
    cfg = noise_config()
    cfg.solver.precision = precision
    cfg.physics.gamma_C = 0.7
    cfg.physics.R = 0.2
    cfg.noise.seed = 123
    grid = SimpleNamespace(shape=(256,), spacing=(0.4,))
    dtype = np.float32 if precision == "single" else np.float64
    complex_dtype = np.complex64 if precision == "single" else np.complex128
    active = np.full((1, 1, 256), 0.5, dtype=dtype)
    absent = np.zeros((1, 1, 256), dtype=complex_dtype)
    zero = absent.copy()
    NoiseApplier(cfg, grid).apply_arrays(absent, active, 7)
    NoiseApplier(cfg, grid, absorption_rate=np.zeros(grid.shape)).apply_arrays(zero, active, 7)
    words = philox4x32(counter_words(np.arange(256), 7), cfg.noise.seed)
    re, im = normal_pair(words, precision)
    sigma = np.sqrt(dtype(cfg.noise.stochastic_strength) *
                    (dtype(cfg.physics.gamma_C) + dtype(cfg.physics.R) * active[0, 0]) *
                    dtype(cfg.solver.dt / (4.0 * grid.spacing[0])))
    expected = (sigma * (re + 1j * im)).astype(complex_dtype)
    np.testing.assert_array_equal(absent[0, 0], expected)
    np.testing.assert_array_equal(zero, absent)


@pytest.mark.parametrize("absorption", ("cap", "mask"))
def test_absorber_preserves_central_wigner_vacuum(absorption):
    compute_engine.xp = np
    compute_engine.use_gpu = False
    cfg = noise_config()
    cfg.grid.nx = 200
    cfg.grid.lx = 40.0
    cfg.physics.gamma_C = 1.0
    cfg.solver.method = "split-step-fft"
    cfg.solver.total_time = 30.0
    cfg.boundary_condition.absorption = absorption
    cfg.boundary_condition.strength = 5.0
    cfg.boundary_condition.mask_width_percent = 0.2
    controller = SimulationController(cfg, members=[{"noise.seed": seed} for seed in range(8)])
    controller.run()
    dx = cfg.grid.lx / cfg.grid.nx
    density = np.mean(np.abs(controller.state.field[:, 0, 60:140]) ** 2)
    assert (density - 1 / (2 * dx)) / (1 / (2 * dx)) == pytest.approx(0.0, abs=0.10)


@pytest.mark.parametrize("absorption", ("cap", "mask"))
def test_builtin_absorber_rate_matches_profile(absorption):
    compute_engine.xp = np
    cfg = noise_config()
    cfg.boundary_condition.absorption = absorption
    cfg.boundary_condition.strength = 5.0
    grid = SimpleNamespace(shape=(20,))
    strategy = create_absorption_strategy(grid, cfg.boundary_condition, cfg.physics)
    np.testing.assert_array_equal(strategy.density_loss_rate(), 5 * strategy.absorption_profile)


def test_cuda_noise_sources_include_rate_only_when_requested():
    for precision, real in (("single", "float"), ("double", "double")):
        plain = cuda_source(precision)
        absorbed = cuda_source(precision, True)
        assert "absorption_rate" not in plain
        assert f"const {real}* absorption_rate" in absorbed
        assert "absorption_rate[j % spatial_n]" in absorbed
        assert "absorption_rate" not in device_source(precision)
        assert "gamma + absorption_rate + scattering * active" in device_source(precision, True)
        spinor = spinor_local_source(precision, "single", noise=True, absorption=True)
        assert "noise_absorption_rate[cell]" in spinor
        assert "gamma + absorption_rate + scattering * active" in spinor
        source = build_kernel_source_1d("periodic", real, "single")[2]
        fused = _fused_noise_source(source, real, "single", True, True, True)
        assert "noise_absorption_rate[spatial]" in fused
        tile_source = build_tiled_1d_kernel_source(
            "periodic", real, "single", 32, True, True, True)
        tiled = _tiled_wigner_source(tile_source, real, "single", True, True, True)
        assert "noise_absorption_rate[gid]" in tiled


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ("single", "double"))
@pytest.mark.parametrize("components", (1, 2))
def test_gpu_absorber_increment_matches_cpu(precision, components, use_gpu):
    if not use_gpu or not has_cuda_device():
        pytest.skip("CUDA device unavailable")
    import cupy as cp

    cfg = noise_config()
    cfg.solver.precision = precision
    cfg.physics.R = 0.3
    other = deepcopy(cfg)
    other.noise.seed = 89
    other.noise.stochastic_strength = 1.4
    members = [cfg, other]
    grid = SimpleNamespace(shape=(128,), spacing=(0.5,))
    rate = np.linspace(0.0, 5.0, 128)
    real = np.float32 if precision == "single" else np.float64
    complex_dtype = np.complex64 if precision == "single" else np.complex128
    active = np.full((2, components, 128), 0.5, dtype=real)
    cpu = np.zeros((2, components, 128), dtype=complex_dtype)
    compute_engine.xp = np
    compute_engine.use_gpu = False
    NoiseApplier(cfg, grid, members, rate).apply_arrays(cpu, active, 7)
    compute_engine.configure(ComputeEngineParameters(use_gpu=True))
    gpu = cp.zeros(cpu.shape, dtype=complex_dtype)
    NoiseApplier(cfg, grid, members, cp.asarray(rate)).apply_arrays(gpu, cp.asarray(active), 7)
    tolerance = 2e-6 if precision == "single" else 2e-14
    np.testing.assert_allclose(cp.asnumpy(gpu), cpu, rtol=tolerance, atol=tolerance)


@pytest.mark.gpu
@pytest.mark.parametrize("method", ("rk4-cuda", "ifrk-fft-cuda", "split-step-fft-cuda"))
@pytest.mark.parametrize("spin", ("scalar", "spinor"))
def test_gpu_solver_absorber_noise_paths(method, spin, use_gpu):
    if not use_gpu or not has_cuda_device():
        pytest.skip("CUDA device unavailable")
    import cupy as cp

    cfg = noise_config()
    cfg.compute_engine.use_gpu = True
    cfg.grid.nx = 64
    cfg.grid.lx = 12.8
    cfg.physics.spin = spin
    cfg.solver.method = method
    cfg.solver.total_time = cfg.solver.dt
    cfg.boundary_condition.absorption = "cap"
    cfg.boundary_condition.strength = 5.0
    controller = SimulationController(cfg)
    assert controller.model.noise.absorption_rate is not None
    controller.run()
    assert bool(cp.all(cp.isfinite(controller.state.field)))
