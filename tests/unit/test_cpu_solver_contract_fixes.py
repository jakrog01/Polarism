"""Regression cases for split-step order and solver contracts."""
from __future__ import annotations

from types import SimpleNamespace
import warnings

import numpy as np
import pytest

from polarism import SimulationController, SolverCapabilities, StepReport
from polarism.compute_engine import has_cuda_device
from polarism.config.validation import ConfigValidationError, validate_config
from polarism.model_terms import available_terms
from polarism.solver.abstract_solver import AbstractSolver
from polarism.solver.solver_compatibility import SolverCompatibilityError, check_solver_compatibility
from polarism.solver.solver_registry import available_solvers
from polarism.solver.split_step_fft_cuda_solver import _feature_source, kernel_source, spinor_local_source
from polarism.solver.step_controller import StepController
from tests.unit.conftest import small_config
from tests.unit.test_adaptive_dt import configuration, uniform_run
from tests.unit.test_split_step_extra_terms import (
    DensityEnergy, DensityLoss, _config, _run, density_terms,
)


@pytest.mark.parametrize("case", ("built_in_energy_extra_loss", "built_in_loss_extra_energy"))
def test_cpu_mixed_local_terms_retain_second_order(density_terms, case):
    errors = []
    for dt in (0.1, 0.05, 0.025):
        cfg = _config("split-step-fft", dt)
        if case == "built_in_energy_extra_loss":
            cfg.physics.g_C = 0.4
            cfg.terms = {"split-step-density-loss": {"alpha": 1.0}}
        else:
            cfg.physics.gamma_C = 0.5
            cfg.terms = {"split-step-density-energy": {"g": 0.4}}
        initial, field = _run(cfg, False, False)
        rho0 = abs(initial) ** 2
        if case == "built_in_energy_extra_loss":
            exact = initial / np.sqrt(1 + rho0) * np.exp(-0.4j * np.log1p(rho0))
        else:
            exact = initial * np.exp(-0.25) * np.exp(
                -0.4j * rho0 * (1 - np.exp(-0.5)) / 0.5
            )
        errors.append(float(np.max(abs(field - exact))))
    assert 3.5 < errors[0] / errors[1] < 4.5
    assert 3.5 < errors[1] / errors[2] < 4.5


@pytest.mark.gpu
@pytest.mark.parametrize("spinor,fallback", ((False, False), (True, False), (True, True)))
@pytest.mark.parametrize("case", ("built_in_energy_extra_loss", "built_in_loss_extra_energy"))
def test_cuda_mixed_local_terms_match_cpu(density_terms, spinor, fallback, case):
    if not has_cuda_device():
        pytest.skip("CUDA device unavailable")
    cfg = _config("split-step-fft-cuda", 0.025, spinor)
    if case == "built_in_energy_extra_loss":
        cfg.physics.g_C = 0.4
        cfg.terms = {"split-step-density-loss": {"alpha": 1.0}}
    else:
        cfg.physics.gamma_C = 0.5
        cfg.terms = {"split-step-density-energy": {"g": 0.4}}
    cpu_cfg = _config("split-step-fft", 0.025, spinor)
    cpu_cfg.physics.g_C = cfg.physics.g_C
    cpu_cfg.physics.gamma_C = cfg.physics.gamma_C
    cpu_cfg.terms = cfg.terms
    _, cpu_field = _run(cpu_cfg, spinor, False)
    _, gpu_field = _run(cfg, spinor, False, gpu=True, fallback=fallback)
    np.testing.assert_allclose(gpu_field, cpu_field, rtol=2e-10, atol=2e-10)


def test_cuda_sources_split_built_in_flow_only_with_terms():
    terms = (DensityLoss({"alpha": 1.0}, None, None),)
    base = kernel_source("double", "none")
    assert base.count("nonlinear(&re, &im") == 1
    scalar = _feature_source(base, "double", False, terms, False, False)
    spinor_base = spinor_local_source("double", "none")
    spinor = spinor_local_source("double", "none", terms=terms)
    assert scalar.count("nonlinear(&re, &im") == 2
    assert scalar.count("vi_scale, dt*(real)0.5,") == 2
    assert spinor_base.count("gC*rho[c]*phase_time[c]") == 1
    assert spinor.count("gC*rho[c]*phase_time[c]") == 2


def test_adaptive_nondividing_dt_max_lands_on_tick():
    cfg = configuration(dt=0.1, total_time=2.0)
    cfg.solver.dt_max = 0.025
    run = uniform_run(cfg)
    assert run.state.t == 2.0
    assert run.step_statistics["dt_min"] > 1e-3


def test_step_controller_restores_rejection_feedback():
    tableau = SimpleNamespace(order=5, embedded_order=4)
    settings = SimpleNamespace(dt=1.0, dt_max=None, tableau="unused")
    solver = SimpleNamespace(config=SimpleNamespace(solver=settings), tableau=tableau)
    first = StepController(solver)
    state = SimpleNamespace(t=0.0)

    def reject(model, current, h):
        return StepReport(False, 4.0)

    solver.step = reject
    assert not first.trial(solver, None, state, 1.0)
    saved = first.state_dict()
    assert saved["no_growth"] is True
    restored = StepController(solver)
    restored.load_state_dict(saved)

    def accept(model, current, h):
        current.t += h
        return StepReport(True, 1e-4)

    solver.step = accept
    first.trial(solver, None, state, 1.0)
    restored.trial(solver, None, SimpleNamespace(t=0.0), 1.0)
    assert restored.h_next == first.h_next
    with pytest.raises(KeyError, match="no_growth"):
        restored.load_state_dict({key: value for key, value in saved.items()
                                  if key != "no_growth"})


def test_potential_capability_rejects_nonzero_potential(monkeypatch):
    class NoPotential:
        capabilities = SolverCapabilities(potential=False)

    monkeypatch.setitem(available_solvers, "no-potential-test", NoPotential)
    cfg = small_config(solver__method="no-potential-test")
    cfg.potential.potential_type = "profile"
    with pytest.raises(SolverCompatibilityError, match="non-zero potential"):
        check_solver_compatibility(cfg)


def test_ip_rk4_passes_signed_reservoir_state_to_reservoir(monkeypatch):
    cfg = _config("ip-rk4", 0.01)
    cfg.reservoir.reservoir_type = "single"
    run = SimulationController(cfg)
    reservoir = run.model.reservoir
    initial = reservoir.get_state()
    captured = []
    monkeypatch.setattr(reservoir, "get_derivatives",
                        lambda field, pump, fields: tuple(np.full_like(x, -1000) for x in fields))
    monkeypatch.setattr(reservoir, "set_state", lambda fields: captured.append(fields))
    run.solver.step(run.model, run.state)
    assert captured
    assert np.min(captured[0][0]) < np.min(initial[0])
    assert np.min(captured[0][0]) < 0


@pytest.mark.parametrize("field", ("components", "ndim", "grid_types", "reservoirs",
                                    "dispersion", "noise", "quantitative_reservoirs"))
def test_capability_set_fields_reject_strings(field):
    with pytest.raises(TypeError, match=field):
        SolverCapabilities(**{field: "periodic"})


@pytest.mark.parametrize("method,value", (("rk4-fdm", "bogus"),
                                          ("rk4-fdm", "isotropic-9pt"),
                                          ("split-step-fft", "isotropic-9pt")))
def test_laplacian_validation_rejects_ignored_or_unknown_values(method, value):
    cfg = small_config(solver__method=method, solver__laplacian=value)
    with pytest.raises(ConfigValidationError, match="solver.laplacian"):
        validate_config(cfg)


def test_fixed_step_rejection_raises():
    class RejectingSolver(AbstractSolver):
        def step(self, model, state, dt=None):
            return StepReport(False)

    solver = object.__new__(RejectingSolver)
    solver.config = SimpleNamespace(solver=SimpleNamespace(adaptive=False))
    solver.batch_physics = SimpleNamespace(check=lambda field, components: None)
    field = np.zeros((1, 1, 2, 2), dtype=complex)
    state = SimpleNamespace(field=field, _field=field, components=1, step=0)
    with pytest.raises(RuntimeError, match="rejected a fixed step"):
        solver._advance_unwrapped(SimpleNamespace(noise=None), state, 1)


def test_cuda_capability_drives_gpu_warning(monkeypatch):
    class PluginCuda:
        capabilities = SolverCapabilities(cuda=True)

    monkeypatch.setitem(available_solvers, "plugin-cuda-test", PluginCuda)
    monkeypatch.setattr("polarism.solver.solver_compatibility.has_cuda_device", lambda: True)
    cfg = small_config(solver__method="plugin-cuda-test")
    cfg.compute_engine.use_gpu = False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_solver_compatibility(cfg)
    assert any("GPU-optimised" in str(item.message) for item in caught)
    assert available_solvers.lookup("split-step-fft-cuda").capabilities.cuda


def test_cuda_snippet_requirement_uses_capability(monkeypatch):
    class PluginCuda:
        capabilities = SolverCapabilities(cuda=True)

    monkeypatch.setitem(available_solvers, "plugin-cuda-terms-test", PluginCuda)
    monkeypatch.setitem(available_terms, "missing-cuda-test", SimpleNamespace(cuda=None))
    cfg = small_config(solver__method="plugin-cuda-terms-test")
    cfg.terms = {"missing-cuda-test": {}}
    with pytest.raises(SolverCompatibilityError, match="requires a CUDA snippet"):
        check_solver_compatibility(cfg)


def test_scalar_split_step_propagator_uses_run_precision():
    cfg = _config("split-step-fft", 0.01)
    cfg.solver.precision = "single"
    run = SimulationController(cfg)
    assert run.solver._kinetic_propagator_half.dtype == np.dtype("complex64")


def test_custom_tableau_does_not_read_registry_default():
    solver = SimpleNamespace(
        config=SimpleNamespace(solver=SimpleNamespace(dt=0.1, dt_max=None, tableau="custom")),
        tableau=SimpleNamespace(order=5, embedded_order=4),
    )
    assert StepController(solver).k == 5
