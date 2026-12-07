from __future__ import annotations

import numpy as np
import pytest

from polarism.noise.initial_field import make_initial_psi
from polarism.compute_engine import compute_engine, has_cuda_device
from polarism.simulation_state import SimulationState
from types import SimpleNamespace

TOL_MACHINE_F64 = 1e-12


def test_gaussian_initialisation_invariants_and_filter() -> None:
    eps = 1e-3
    psi = make_initial_psi(np, (64, 64), (1.0, 1.0), eps, mode="complex_gaussian_zero_mean", seed=3)
    assert np.isclose(np.sqrt(np.mean(np.abs(psi) ** 2)), eps, rtol=TOL_MACHINE_F64)
    assert abs(np.mean(psi)) < TOL_MACHINE_F64
    filtered = make_initial_psi(np, (64, 64), (0.5, 0.5), eps, mode="filtered_complex_gaussian", k_cutoff_um=1.0, seed=3)
    k = 2 * np.pi * np.fft.fftfreq(64, d=0.5)
    mask = np.sqrt(np.meshgrid(k, k)[0] ** 2 + np.meshgrid(k, k)[1] ** 2) > 1.0
    assert np.isclose(np.sqrt(np.mean(np.abs(filtered) ** 2)), eps, rtol=TOL_MACHINE_F64)
    assert abs(np.mean(filtered)) < TOL_MACHINE_F64
    assert np.max(np.abs(np.fft.fft2(filtered)[mask])) < TOL_MACHINE_F64


def test_legacy_and_seed_contracts() -> None:
    eps = 1e-3
    legacy = make_initial_psi(np, (64, 64), (1.0, 1.0), eps, mode="legacy_positive_uniform", seed=7)
    assert abs(legacy.real.mean() - eps / 2) < eps / 50
    assert abs(legacy.imag.mean() - eps / 2) < eps / 50
    assert abs(legacy.mean()) > eps / 10 and not np.isclose(np.sqrt(np.mean(np.abs(legacy) ** 2)), eps)
    first = make_initial_psi(np, (16, 16), (1.0, 1.0), eps, mode="complex_gaussian_zero_mean", seed=9)
    assert np.array_equal(first, make_initial_psi(np, (16, 16), (1.0, 1.0), eps, mode="complex_gaussian_zero_mean", seed=9))
    assert not np.array_equal(first, make_initial_psi(np, (16, 16), (1.0, 1.0), eps, mode="complex_gaussian_zero_mean", seed=10))


def test_invalid_initialisation_modes() -> None:
    with pytest.raises(ValueError, match="DC bin"):
        make_initial_psi(np, (16, 16), (1.0, 1.0), 1e-3, mode="filtered_complex_gaussian", k_cutoff_um=0.1, seed=1)
    with pytest.raises(ValueError, match="legacy_positive_uniform"):
        make_initial_psi(np, (8, 8), (1.0, 1.0), 1e-3, mode="bad", seed=1)


@pytest.mark.parametrize("shape", [(1,), (1, 1)])
def test_zero_mean_one_cell_requires_nonzero_mean_or_zero_amplitude(shape) -> None:
    with pytest.raises(ValueError, match="at least two cells"):
        make_initial_psi(np, shape, (1.0,) * len(shape), 1e-3, seed=7)
    np.testing.assert_array_equal(
        make_initial_psi(np, shape, (1.0,) * len(shape), 0, seed=7),
        np.zeros(shape),
    )


def test_initial_spinor_component_stream_does_not_collide_with_next_seed() -> None:
    compute_engine.xp = np
    compute_engine.use_gpu = False
    grid = SimpleNamespace(shape=(64,), spacing=(1.0,), ndim=1)
    first = SimulationState(grid, 1e-3, "double", seed=5, components=2)
    next_seed = SimulationState(grid, 1e-3, "double", seed=6, components=2)
    assert not np.array_equal(first.psi[1], next_seed.psi[0])
    np.testing.assert_array_equal(first.psi[0],
        make_initial_psi(np, grid.shape, grid.spacing, 1e-3, seed=5))


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["legacy_positive_uniform", "complex_gaussian_zero_mean", "filtered_complex_gaussian"])
def test_same_seed_gives_same_noise_on_cpu_and_gpu(mode, use_gpu) -> None:
    if not use_gpu or not has_cuda_device():
        pytest.skip("CUDA device unavailable")
    cp = pytest.importorskip("cupy")
    kwargs = dict(mode=mode, k_cutoff_um=2.0, seed=42)
    cpu = make_initial_psi(np, (64, 48), (1.0, 1.0), 1e-3, **kwargs)
    gpu = cp.asnumpy(make_initial_psi(cp, (64, 48), (1.0, 1.0), 1e-3, **kwargs))
    np.testing.assert_allclose(gpu, cpu, rtol=0, atol=1e-15)
