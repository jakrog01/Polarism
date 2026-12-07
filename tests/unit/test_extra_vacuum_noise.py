"""Matched noise covariance and solver integration tests."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from polarism.compute_engine import compute_engine, has_cuda_device
from polarism.config.simulation_parameters import ComputeEngineParameters
from polarism.grid.create_grid import create_grid
from polarism.model import Model
from polarism.model_terms import Term, CudaSnippet, available_terms
from polarism.noise.extra import ExtraVacuumNoise
from polarism.noise.philox import counter_words, normal_pair, philox4x32
from polarism.simulation_controller import SimulationController
from polarism.solver.solver_compatibility import SolverCompatibilityError, check_solver_compatibility
from tests.unit.conftest import small_config


class ConstantRate(Term):
    """Constant amplitude gain or loss in inverse ps."""

    category = "rate"
    cuda = CudaSnippet("rate", (("double", "rate"),))

    def coefficient(self, field, reservoir, reservoir_fields, t):
        """Return the configured rate.

        Parameters
        ----------
        field : array_like
            Condensate field.
        reservoir : object
            Reservoir model.
        reservoir_fields : tuple
            Reservoir state.
        t : float
            Time in ps.

        Returns
        -------
        float
            Amplitude rate in ps⁻¹.
        """
        return self.params["rate"]


def _config(method="rk4-fdm", ndim=1):
    """Build a quiet periodic Wigner setup for direct noise sampling."""
    cfg = small_config(grid__ndim=ndim, solver__method=method)
    cfg.noise.initial = "none"
    cfg.noise.stochastic = "wigner"
    cfg.noise.enabled = True
    cfg.noise.seed = 123
    cfg.noise.stochastic_strength = 0.8
    cfg.physics.R = 0
    cfg.physics.gamma_C = 0
    cfg.physics.g_C = cfg.physics.g_R = cfg.physics.g_I = 0
    cfg.physics.kinetic_relaxation_eta = 0.3
    cfg.laser.P0 = 0
    return cfg


def _grid(cfg, shape):
    """Set grid shape and nonidentical two-dimensional spacings."""
    cfg.grid.nx = shape[-1]
    cfg.grid.lx = shape[-1] * 0.4
    if len(shape) == 2:
        cfg.grid.ny = shape[0]
        cfg.grid.ly = shape[0] * (0.4 if cfg.solver.laplacian == "isotropic-9pt" else 0.7)
    return create_grid(cfg.grid)


def _symbol(stencil, shape, spacing):
    """Return the exact negative Laplacian plane-wave symbol."""
    freq = np.meshgrid(*(2 * np.pi * np.fft.fftfreq(n) for n in shape), indexing="ij")
    if stencil == "spectral":
        return sum((q / d) ** 2 for q, d in zip(freq, spacing))
    result = sum(4 * np.sin(q / 2) ** 2 / d**2 for q, d in zip(freq, spacing))
    if stencil == "isotropic-9pt":
        qy, qx = freq
        h = spacing[-1]
        result = ((20 - 8 * (np.cos(qx) + np.cos(qy))
                   - 4 * np.cos(qx) * np.cos(qy)) / (6 * h**2))
    return result


@pytest.mark.parametrize("method,shape,stencil", [
    ("rk4-fdm", (32,), "five-point"),
    ("rk4-fdm-fused", (12, 16), "five-point"),
    ("rk4-cuda", (12, 16), "isotropic-9pt"),
    ("ip-rk4", (32,), "spectral"),
    ("ifrk-fft-cuda", (12, 16), "spectral"),
])
def test_eta_empirical_covariance_and_solver_symbol(method, shape, stencil):
    compute_engine.xp = np
    compute_engine.use_gpu = False
    cfg = _config(method, len(shape))
    cfg.solver.laplacian = stencil if stencil != "spectral" else "five-point"
    grid = _grid(cfg, shape)
    noise = ExtraVacuumNoise(cfg, grid, [cfg], ())
    assert noise.stencil == stencil
    symbol = _symbol(stencil, shape, grid.spacing)
    index = tuple(1 for _ in shape)
    coordinates = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    plane = np.exp(1j * sum(2 * np.pi * k * x / n for k, x, n in zip(index, coordinates, shape)))
    if stencil == "spectral":
        applied = np.fft.ifftn(-grid.k_squared * np.fft.fftn(plane))
    elif stencil == "isotropic-9pt":
        from polarism.solver.rk4_cuda_solver import RK4CudaSolver
        applied = np.empty_like(plane)
        solver = object.__new__(RK4CudaSolver)
        solver.xp = np
        solver._inv_dx2 = 1 / grid.dx**2
        solver.grid_type = "periodic"
        solver._cpu_laplacian_9pt(plane, applied)
    else:
        from polarism.model import Model
        model = object.__new__(Model)
        model.xp = np
        model.grid = grid
        applied = np.empty_like(plane)
        model._laplacian(plane, applied)
    np.testing.assert_allclose(applied, -symbol[index] * plane, rtol=1e-12, atol=1e-12)
    power = np.zeros(shape)
    samples = 350
    field = np.zeros((1, 1, *shape), dtype=np.complex128)
    reservoir = SimpleNamespace(get_state=lambda: (), get_active_density=lambda _: np.ones(field.shape))
    model = SimpleNamespace(reservoir=reservoir)
    state = SimpleNamespace(field=field, t=0.0, invalidate_psi_k=lambda: None)
    for step in range(samples):
        field.fill(0)
        noise.apply(model, state, step)
        power += np.abs(np.fft.fftn(field[0, 0], norm="ortho")) ** 2
    mask = symbol > 1e-10
    expected = (cfg.noise.stochastic_strength * cfg.solver.dt
                / (2 * np.prod(grid.spacing)) * cfg.physics.kinetic_relaxation_eta
                * cfg.physics.hbar / cfg.physics.m_eff * symbol)
    np.testing.assert_allclose(power[mask] / samples, expected[mask], rtol=0.25, atol=0.15 * expected.max())


@pytest.mark.parametrize("gain", (-0.7, 0.7))
def test_rate_variance_and_stream_independence(gain):
    compute_engine.xp = np
    compute_engine.use_gpu = False
    cfg = _config()
    cfg.physics.kinetic_relaxation_eta = 0
    grid = _grid(cfg, (8192,))
    term = ConstantRate({"rate": gain}, grid, None)
    extra = ExtraVacuumNoise(cfg, grid, [cfg], (term,))
    field = np.zeros((1, 1, *grid.shape), dtype=np.complex128)
    reservoir = SimpleNamespace(get_state=lambda: (), get_active_density=lambda _: 0)
    model = SimpleNamespace(reservoir=reservoir, extra_population_noise_rate=lambda *_: np.full(field.shape, 2 * abs(gain)))
    state = SimpleNamespace(field=field, t=0.01, invalidate_psi_k=lambda: None)
    extra.apply(model, state, 4)
    expected = cfg.noise.stochastic_strength * 2 * abs(gain) * cfg.solver.dt / (2 * grid.dx)
    assert np.mean(abs(field) ** 2) == pytest.approx(expected, rel=0.05)
    base = philox4x32(counter_words(np.arange(grid.nx), 4, 1), cfg.noise.seed)
    re, im = normal_pair(base, "double")
    assert not np.array_equal(extra._draw(0, 4, 8), re + 1j * im)


def test_rate_and_eta_component_streams_are_distinct_at_large_step():
    compute_engine.xp = np
    compute_engine.use_gpu = False
    cfg = _config()
    grid = _grid(cfg, (4096,))
    extra = ExtraVacuumNoise(cfg, grid, [cfg], ())
    step = (1 << 33) + 7
    streams = (8, 9, 16, 17, 24, 25)
    draws = [extra._draw(0, step, stream) for stream in streams]
    for left in range(len(draws)):
        for right in range(left + 1, len(draws)):
            assert not np.array_equal(draws[left], draws[right])
            assert abs(float(np.vdot(draws[left], draws[right]).real / grid.nx)) < 0.06


def test_negative_extra_rate_and_density_are_clamped():
    compute_engine.xp = np
    compute_engine.use_gpu = False
    cfg = _config()
    grid = _grid(cfg, (8,))
    extra = ExtraVacuumNoise(cfg, grid, [cfg], (ConstantRate({"rate": 0.1}, grid, None),))
    field = np.zeros((1, 1, 8), dtype=np.complex128)
    reservoir = SimpleNamespace(get_state=lambda: (), get_active_density=lambda _: -np.ones(field.shape))
    model = SimpleNamespace(reservoir=reservoir,
                            extra_population_noise_rate=lambda *_: -np.ones(field.shape))
    state = SimpleNamespace(field=field, t=0.0, invalidate_psi_k=lambda: None)
    extra.apply(model, state, 3)
    np.testing.assert_array_equal(field, 0)


def test_rate_channels_add_without_cancellation():
    compute_engine.xp = np
    field = np.zeros((2, 2, 8), dtype=np.complex128)
    model = object.__new__(Model)
    model.xp = np
    model.reservoir = object()
    model.terms = (ConstantRate({"rate": 0.4}, None, None),
                   ConstantRate({"rate": -0.6}, None, None))
    rate = model.extra_population_noise_rate(field, (), 0.0)
    assert rate.shape == field.shape
    np.testing.assert_array_equal(rate, np.full(field.shape, 2.0))


def test_compatibility_and_inactive_wiring(monkeypatch):
    monkeypatch.setitem(available_terms, "extra-constant-rate", ConstantRate)
    cfg = _config()
    check_solver_compatibility(cfg)
    cfg.grid.grid_type = "closed-interval"
    with pytest.raises(SolverCompatibilityError, match="requires a periodic grid"):
        check_solver_compatibility(cfg)
    cfg.noise.stochastic = "none"
    check_solver_compatibility(cfg)
    cfg = _config()
    cfg.physics.kinetic_relaxation_eta = 0
    controller = SimulationController(cfg)
    assert controller.model.extra_noise is None
    cfg.terms = {"extra-constant-rate": {"rate": -0.5}}
    controller = SimulationController(cfg)
    assert controller.model.extra_noise is not None


@pytest.mark.parametrize("method", ("rk4-fdm", "ip-rk4", "rk4-cuda", "ifrk-fft-cuda",
                                    "split-step-fft"))
def test_advance_wrapper_counts_once(method, monkeypatch):
    monkeypatch.setitem(available_terms, "extra-constant-rate", ConstantRate)
    cfg = _config(method)
    cfg.physics.kinetic_relaxation_eta = 0
    cfg.terms = {"extra-constant-rate": {"rate": -0.5}}
    cfg.solver.total_time = 3 * cfg.solver.dt
    controller = SimulationController(cfg)
    calls = []
    controller.model.extra_noise.apply = lambda model, state, step: calls.append(step)
    controller.solver.advance(controller.model, controller.state, 3)
    assert calls == [0, 1, 2]
    assert controller.state.step == 3
    assert controller.state.t == pytest.approx(3 * cfg.solver.dt)


def test_no_extra_noise_reproduces_baseline():
    cfg = _config()
    cfg.physics.kinetic_relaxation_eta = 0
    first = SimulationController(cfg)
    second = SimulationController(deepcopy(cfg))
    assert first.model.extra_noise is second.model.extra_noise is None
    first.solver.advance(first.model, first.state, 4)
    second.solver.advance(second.model, second.state, 4)
    np.testing.assert_array_equal(first.state.field, second.state.field)
    assert first.state.step == second.state.step == 4
    assert first.state.t == second.state.t == pytest.approx(4 * cfg.solver.dt)


def test_member_specific_eta_strength_and_spinor_density():
    compute_engine.xp = np
    compute_engine.use_gpu = False
    cfg = _config()
    grid = _grid(cfg, (4096,))
    other = deepcopy(cfg)
    other.noise.seed = 987
    other.noise.stochastic_strength = 0
    other.physics.kinetic_relaxation_eta *= 2
    other.physics.m_eff *= 2
    third = deepcopy(cfg)
    third.physics.kinetic_relaxation_eta *= 3
    third.physics.hbar *= 2
    third.physics.m_eff *= 2
    extra = ExtraVacuumNoise(cfg, grid, [cfg, other, third], ())
    field = np.zeros((3, 2, grid.nx), dtype=np.complex128)
    density = np.ones_like(field.real)
    density[0, 1] = 4
    density[2, 1] = 4
    reservoir = SimpleNamespace(get_state=lambda: (), get_active_density=lambda _: density)
    model = SimpleNamespace(reservoir=reservoir)
    state = SimpleNamespace(field=field, t=0.01, invalidate_psi_k=lambda: None)
    extra.apply(model, state, 3)
    assert np.all(field[1] == 0)
    np.testing.assert_allclose(field[2], np.sqrt(3) * field[0], rtol=1e-13, atol=1e-13)
    ratio = np.mean(abs(field[0, 1]) ** 2) / np.mean(abs(field[0, 0]) ** 2)
    assert ratio == pytest.approx(4, rel=0.12)


@pytest.mark.parametrize("method", ("rk4-fdm-fused", "ifrk4-fft-cuda"))
def test_eta_wrapper_for_inherited_and_fused_solvers(method):
    cfg = _config(method)
    controller = SimulationController(cfg)
    calls = []
    controller.model.extra_noise.apply = lambda model, state, step: calls.append(step)
    controller.solver.advance(controller.model, controller.state, 3)
    assert calls == [0, 1, 2]
    assert controller.state.step == 3


@pytest.mark.parametrize("channel", ("quiet", "eta", "rate"))
def test_stationary_vacuum_density(channel, monkeypatch):
    compute_engine.xp = np
    compute_engine.use_gpu = False
    monkeypatch.setitem(available_terms, "extra-constant-rate", ConstantRate)
    cfg = _config()
    cfg.grid.nx = 64
    cfg.grid.lx = 6.4
    cfg.solver.dt = 0.001
    cfg.solver.total_time = 0.6
    cfg.physics.gamma_R = 0
    cfg.physics.kinetic_relaxation_eta = 0.1 if channel == "eta" else 0
    if channel == "rate":
        cfg.terms = {"extra-constant-rate": {"rate": -5.0}}
    members = [{"noise.seed": seed} for seed in range(16)]
    controller = SimulationController(cfg, members=members)
    vacuum = cfg.noise.stochastic_strength / (2 * controller.grid.dx)
    rng = np.random.default_rng(42)
    initial = np.sqrt(vacuum / 2) * (rng.normal(size=(16, 1, 64)) + 1j * rng.normal(size=(16, 1, 64)))
    controller.set_initial_state(initial, reservoir_state=(np.ones((16, 1, 64)),))
    controller.solver.advance(controller.model, controller.state, 600)
    density = np.mean(np.abs(controller.state.field) ** 2)
    assert density == pytest.approx(vacuum, rel=0.10)


@pytest.mark.gpu
@pytest.mark.parametrize("stencil,shape", [("five-point", (32,)), ("isotropic-9pt", (12, 16)), ("spectral", (32,))])
@pytest.mark.parametrize("components", (1, 2))
def test_gpu_draws_match_cpu(stencil, shape, components, use_gpu):
    if not use_gpu or not has_cuda_device():
        pytest.skip("CUDA unavailable")
    import cupy as cp

    method = "ip-rk4" if stencil == "spectral" else "rk4-cuda"
    cfg = _config(method, len(shape))
    cfg.solver.laplacian = stencil if stencil != "spectral" else "five-point"
    compute_engine.xp = np
    compute_engine.use_gpu = False
    grid = _grid(cfg, shape)
    members = [cfg, deepcopy(cfg)]
    members[1].noise.seed = 234
    cpu = ExtraVacuumNoise(cfg, grid, members, ())
    reference = np.stack([[cpu._laplacian_noise(m, c, 5) for c in range(components)] for m in range(2)])
    compute_engine.configure(ComputeEngineParameters(use_gpu=True))
    gpu = ExtraVacuumNoise(cfg, grid, members, ())
    actual = cp.asnumpy(cp.stack([cp.stack([gpu._laplacian_noise(m, c, 5) for c in range(components)]) for m in range(2)]))
    np.testing.assert_allclose(actual, reference, rtol=2e-6, atol=2e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("stencil,shape", [("five-point", (32,)), ("isotropic-9pt", (12, 16)),
                                           ("spectral", (32,))])
@pytest.mark.parametrize("components", (1, 2))
def test_gpu_complete_increment_matches_cpu(stencil, shape, components, use_gpu):
    if not use_gpu or not has_cuda_device():
        pytest.skip("CUDA unavailable")
    import cupy as cp

    method = "ip-rk4" if stencil == "spectral" else "rk4-cuda"
    cfg = _config(method, len(shape))
    cfg.solver.laplacian = stencil if stencil != "spectral" else "five-point"
    compute_engine.xp = np
    compute_engine.use_gpu = False
    grid = _grid(cfg, shape)
    other = deepcopy(cfg)
    other.noise.seed = 987
    other.noise.stochastic_strength = 1.2
    other.physics.kinetic_relaxation_eta = 0.12
    other.physics.m_eff *= 1.5
    members = [cfg, other]
    shape_field = (2, components, *shape)
    density = np.full(shape_field, 0.7)
    rate = np.full(shape_field, 0.9)
    term = ConstantRate({"rate": -0.45}, grid, None)

    def apply(backend):
        field = backend.zeros(shape_field, dtype=backend.complex128)
        local_density = backend.asarray(density)
        local_rate = backend.asarray(rate)
        reservoir = SimpleNamespace(get_state=lambda: (), get_active_density=lambda _: local_density)
        model = SimpleNamespace(reservoir=reservoir, extra_population_noise_rate=lambda *_: local_rate)
        state = SimpleNamespace(field=field, t=0.01, invalidate_psi_k=lambda: None)
        ExtraVacuumNoise(cfg, grid, members, (term,)).apply(model, state, 7)
        return field

    reference = apply(np)
    compute_engine.configure(ComputeEngineParameters(use_gpu=True))
    actual = cp.asnumpy(apply(cp))
    np.testing.assert_allclose(actual, reference, rtol=2e-6, atol=2e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("method,eta", [("rk4-cuda", True), ("ifrk-fft-cuda", True),
                                      ("split-step-fft-cuda", False)])
@pytest.mark.parametrize("spin", ("scalar", "spinor"))
def test_gpu_solver_extra_noise_stays_finite(method, eta, spin, use_gpu, monkeypatch):
    if not use_gpu or not has_cuda_device():
        pytest.skip("CUDA unavailable")
    import cupy as cp

    monkeypatch.setitem(available_terms, "extra-constant-rate", ConstantRate)
    cfg = _config(method)
    cfg.compute_engine.use_gpu = True
    cfg.physics.spin = spin
    cfg.physics.kinetic_relaxation_eta = 0.03 if eta else 0
    cfg.terms = {"extra-constant-rate": {"rate": -0.2}}
    cfg.solver.total_time = 3 * cfg.solver.dt
    members = [{"noise.seed": 11}, {"noise.seed": 12}]
    controller = SimulationController(cfg, members=members)
    controller.solver.advance(controller.model, controller.state, 3)
    assert cp.all(cp.isfinite(controller.state.field))
    assert controller.state.step == 3
