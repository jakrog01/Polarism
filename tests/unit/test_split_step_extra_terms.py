"""Accuracy and CUDA parity for split-step extra-term midpoint updates."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from polarism import SimulationController, Term
from polarism.compute_engine import has_cuda_device
from polarism.model_terms import CudaSnippet, available_terms, register_term
from polarism.solver.split_step_fft_cuda_solver import (
    _feature_source, kernel_source, spinor_local_source,
)
from tests.unit.conftest import small_config


class DensityLoss(Term):
    category = "rate"
    cuda = CudaSnippet("-0.5 * alpha * rho", (("double", "alpha"),))

    def coefficient(self, field, reservoir, reservoir_fields, t):
        return -0.5 * self.params["alpha"] * abs(field) ** 2


class DensityEnergy(Term):
    category = "energy"
    cuda = CudaSnippet("g * rho", (("double", "g"),))

    def coefficient(self, field, reservoir, reservoir_fields, t):
        return self.params["g"] * abs(field) ** 2


@pytest.fixture
def density_terms():
    saved = dict(available_terms)
    register_term("split-step-density-loss")(DensityLoss)
    register_term("split-step-density-energy")(DensityEnergy)
    yield
    available_terms.clear()
    available_terms.update(saved)


def _config(method, dt, spinor=False, graphs=False):
    cfg = small_config(grid__ndim=1)
    cfg.grid.nx = 16
    cfg.grid.lx = 16.0
    cfg.solver.method = method
    cfg.solver.dt = dt
    cfg.solver.total_time = 1.0
    cfg.solver.precision = "double"
    cfg.solver.cuda_graphs = graphs
    cfg.reservoir.reservoir_type = "none"
    cfg.physics.spin = "spinor" if spinor else "scalar"
    cfg.physics.hbar = 1.0
    cfg.physics.m_eff = 1.0
    cfg.physics.g_C = cfg.physics.g_R = cfg.physics.g_I = 0.0
    cfg.physics.alpha_2 = 0.0
    cfg.physics.zeeman = cfg.physics.te_tm = 0.0
    cfg.physics.R = cfg.physics.gamma_C = 0.0
    cfg.laser.P0 = 0.0
    cfg.noise.enabled = False
    cfg.noise.initial = "none"
    cfg.noise.seed = 17
    cfg.result.save_results = False
    return cfg


def _initial(spinor, batched, nx):
    amplitudes = (0.8 + 0.3j, 0.5 - 0.2j) if spinor else (0.8 + 0.3j,)
    single = np.stack([np.full(nx, value, dtype=np.complex128)
                       for value in amplitudes]) if spinor else np.full(
                           nx, amplitudes[0], dtype=np.complex128)
    if not batched:
        return single
    single = single if spinor else single[None]
    return np.stack((single, single * 1.2))


def _run(cfg, spinor, batched, gpu=False, fallback=False):
    current = deepcopy(cfg)
    current.compute_engine.use_gpu = gpu
    members = [{}, {}] if batched else None
    run = SimulationController(current, members=members)
    initial = _initial(spinor, batched, run.grid.nx)
    run.set_initial_state(initial)
    if fallback:
        run.solver._spinor_fast_supported = lambda model: False
    run.run()
    field = run.state.psi
    if gpu:
        import cupy as cp
        field = cp.asnumpy(field)
    return initial.reshape(field.shape), field


def _density_error(initial, field, alpha):
    exact = abs(initial) ** 2 / (1 + alpha * abs(initial) ** 2)
    return float(np.max(abs(abs(field) ** 2 - exact)))


def _coupled_exact(initial, alpha, g):
    factor = 1 + alpha * abs(initial) ** 2
    return initial / np.sqrt(factor) * np.exp(-1j * g * np.log(factor) / alpha)


@pytest.mark.parametrize("spinor", (False, True))
@pytest.mark.parametrize("batched", (False, True))
def test_cpu_density_loss_is_second_order(density_terms, spinor, batched):
    errors = []
    for dt in (0.1, 0.05):
        cfg = _config("split-step-fft", dt, spinor)
        cfg.terms = {"split-step-density-loss": {"alpha": 1.0}}
        initial, field = _run(cfg, spinor, batched)
        errors.append(_density_error(initial, field, 1.0))
    assert 3.5 < errors[0] / errors[1] < 4.5
    assert errors[1] < 2e-4


@pytest.mark.parametrize("spinor", (False, True))
@pytest.mark.parametrize("batched", (False, True))
def test_cpu_coupled_energy_and_loss_are_second_order(density_terms, spinor, batched):
    errors = []
    for dt in (0.1, 0.05):
        cfg = _config("split-step-fft", dt, spinor)
        cfg.terms = {"split-step-density-loss": {"alpha": 1.0},
                     "split-step-density-energy": {"g": 0.4}}
        initial, field = _run(cfg, spinor, batched)
        errors.append(float(np.max(abs(field - _coupled_exact(initial, 1.0, 0.4)))))
    assert 3.5 < errors[0] / errors[1] < 4.5
    assert errors[1] < 2e-4


@pytest.mark.parametrize("dt", (0.1, 0.05))
@pytest.mark.parametrize("spinor", (False, True))
@pytest.mark.parametrize("batched", (False, True))
def test_cpu_density_energy_has_exact_phase(density_terms, dt, spinor, batched):
    cfg = _config("split-step-fft", dt, spinor)
    cfg.terms = {"split-step-density-energy": {"g": 0.4}}
    initial, field = _run(cfg, spinor, batched)
    expected = initial * np.exp(-0.4j * abs(initial) ** 2 / cfg.physics.hbar)
    np.testing.assert_allclose(field, expected, rtol=0, atol=2e-12)


@pytest.mark.parametrize("graph", (False, True))
def test_cuda_sources_recompute_terms_at_predicted_field(graph):
    terms = (DensityLoss({"alpha": 1.0}, None, None),
             DensityEnergy({"g": 0.4}, None, None))
    scalar_base = kernel_source("double", "none")
    if graph:
        scalar_base = scalar_base.replace(
            "real scale1, real scale2, real vi_scale,",
            "const real* scales, int scale_index, real vi_scale,",
        ).replace("scale1", "scales[scale_index]").replace(
            "scale2", "scales[scale_index+1]")
    scalar = _feature_source(scalar_base, "double", False, terms, False, False)
    spinor = spinor_local_source("double", "none", graph=graph, terms=terms)
    for source in (scalar, spinor):
        assert source.count("term_0_alpha * rho") == 2
        assert source.count("term_1_g * rho") == 2
        assert "half_re" in source and "half_im" in source
        assert source.count("pre*pre+pim*pim") >= 2


@pytest.mark.gpu
@pytest.mark.parametrize("spinor,batched,fallback", (
    (False, False, False), (False, True, False),
    (True, False, False), (True, True, False),
    (True, False, True), (True, True, True),
))
@pytest.mark.parametrize("graphs", (False, True))
def test_cuda_density_loss_matches_cpu_and_converges(
    density_terms, spinor, batched, fallback, graphs, use_gpu,
):
    if not use_gpu or not has_cuda_device():
        pytest.skip("CUDA device unavailable")
    cpu_errors = []
    gpu_errors = []
    for dt in (0.1, 0.05):
        cfg = _config("split-step-fft-cuda", dt, spinor, graphs)
        cfg.terms = {"split-step-density-loss": {"alpha": 1.0},
                     "split-step-density-energy": {"g": 0.4}}
        reference = deepcopy(cfg)
        reference.solver.method = "split-step-fft"
        initial, cpu_field = _run(reference, spinor, batched)
        _, gpu_field = _run(cfg, spinor, batched, gpu=True, fallback=fallback)
        np.testing.assert_allclose(gpu_field, cpu_field, rtol=2e-10, atol=2e-10)
        cpu_errors.append(_density_error(initial, cpu_field, 1.0))
        gpu_errors.append(_density_error(initial, gpu_field, 1.0))
    assert 3.5 < cpu_errors[0] / cpu_errors[1] < 4.5
    assert 3.5 < gpu_errors[0] / gpu_errors[1] < 4.5
    assert gpu_errors[1] < 2e-4
