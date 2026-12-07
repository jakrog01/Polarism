"""Regression coverage for Lawson CUDA batch and graph behavior."""
from __future__ import annotations

import numpy as np
import pytest

from polarism.compute_engine import has_cuda_device
from polarism.config.validation import validate_config
from polarism.model_terms import Term, available_terms, register_term
from polarism.simulation_controller import SimulationController
from polarism.solver.solver_compatibility import (SolverCompatibilityError,
                                                   check_solver_compatibility)
from tests.unit.conftest import small_config


def _gpu_config(method="ifrk-fft-cuda", graphs=False, ndim=2):
    cfg = small_config(grid__nx=8, grid__ny=8, solver__method=method)
    cfg.grid.ndim = ndim
    cfg.compute_engine.use_gpu = True
    cfg.solver.precision = "double"
    cfg.solver.cuda_graphs = graphs
    cfg.solver.dt = 0.002
    cfg.solver.total_time = 0.008
    cfg.noise.enabled = False
    cfg.laser.laser_type = "pulse-gaussian"
    cfg.laser.sigma_time = 0.02
    return cfg


def _snapshot(run):
    import cupy as cp

    return (cp.asnumpy(run.state.psi),
            tuple(cp.asnumpy(field) for field in run.reservoir.get_state()),
            run.state.t, run.state.step)


def _assert_member_matches(batch, index, separate):
    import cupy as cp

    single_psi = cp.asnumpy(separate.state.psi)
    np.testing.assert_allclose(cp.asnumpy(batch.state.psi[index]).reshape(single_psi.shape),
                               single_psi, rtol=2e-12, atol=2e-12)
    for whole, single in zip(batch.reservoir.get_state(), separate.reservoir.get_state()):
        single = cp.asnumpy(single)
        np.testing.assert_allclose(cp.asnumpy(whole[index]).reshape(single.shape),
                                   single, rtol=2e-12, atol=2e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("graphs", [False, True])
@pytest.mark.parametrize("mode", ["step", "advance"])
def test_scalar_member_complex_potential_matches_separate(graphs, mode):
    if not has_cuda_device():
        pytest.skip("CUDA device unavailable")
    import cupy as cp

    cfg = _gpu_config(graphs=graphs)
    batch = SimulationController(cfg, members=[{}, {}])
    batch.state.psi = cp.ones_like(batch.state.psi)
    potentials = (0.03 - 0.004j, 0.09 - 0.011j)
    batch.potential = cp.stack([
        cp.full((1, *batch.grid.shape), value, dtype=cp.complex128)
        for value in potentials
    ])
    if mode == "step":
        batch.solver.step(batch.model, batch.state, cfg.solver.dt)
    else:
        batch.solver.advance(batch.model, batch.state, 4)
    for index, value in enumerate(potentials):
        separate = SimulationController(cfg, members=[{}])
        separate.state.psi = cp.ones_like(separate.state.psi)
        separate.potential = cp.full((1, 1, *separate.grid.shape), value,
                                     dtype=cp.complex128)
        if mode == "step":
            separate.solver.step(separate.model, separate.state, cfg.solver.dt)
        else:
            separate.solver.advance(separate.model, separate.state, 4)
        _assert_member_matches(batch, index, separate)


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["rk4-cuda", "split-step-fft-cuda", "ifrk-fft-cuda"])
@pytest.mark.parametrize("graphs", [False, True])
def test_1d_member_pulse_coefficient_matches_separate(method, graphs):
    if not has_cuda_device():
        pytest.skip("CUDA device unavailable")
    import cupy as cp

    cfg = _gpu_config(method=method, graphs=graphs, ndim=1)
    members = [{"laser.P0": 0.3}, {"laser.P0": 0.9}]
    batch = SimulationController(cfg, members=members)
    batch.state.psi = cp.full_like(batch.state.psi, 0.02)
    envelope, coefficient = batch.pump_field.separable_terms()[0]
    assert envelope.ndim == 1
    assert cp.asarray(coefficient(0.0)).shape == (2,)
    batch.solver.advance(batch.model, batch.state, 4)
    for index, override in enumerate(members):
        separate = SimulationController(cfg, members=[override])
        separate.state.psi = cp.full_like(separate.state.psi, 0.02)
        separate.solver.advance(separate.model, separate.state, 4)
        _assert_member_matches(batch, index, separate)


@pytest.fixture
def snippetless_term():
    class ConstantEnergy(Term):
        category = "energy"

        def coefficient(self, field, reservoir, reservoir_fields, t):
            return 0.1

    saved = dict(available_terms)
    register_term("ifrk-snippetless-energy")(ConstantEnergy)
    try:
        yield "ifrk-snippetless-energy"
    finally:
        available_terms.clear()
        available_terms.update(saved)


@pytest.mark.parametrize("adaptive", [False, True])
def test_snippetless_term_runs_on_cpu(snippetless_term, adaptive):
    cfg = small_config(grid__nx=8, grid__ny=8, solver__method="ifrk-fft-cuda")
    cfg.compute_engine.use_gpu = False
    cfg.solver.adaptive = adaptive
    cfg.solver.tableau = "dp5" if adaptive else "rk4"
    cfg.terms = {snippetless_term: {}}
    cfg.noise.enabled = False
    validate_config(cfg)
    run = SimulationController(cfg)
    run.state.psi = np.ones_like(run.state.psi)
    assert run.solver._cuda(run.reservoir) is None
    report = run.solver.step(run.model, run.state, cfg.solver.dt)
    assert report.accepted
    assert np.all(np.isfinite(run.state.psi))
    assert np.any(run.state.psi != 1)


@pytest.mark.gpu
def test_snippetless_term_gpu_fixed_rejected_and_adaptive_runs(snippetless_term):
    if not has_cuda_device():
        pytest.skip("CUDA device unavailable")
    import cupy as cp

    cfg = _gpu_config()
    cfg.terms = {snippetless_term: {}}
    with pytest.raises(SolverCompatibilityError, match="CUDA snippet"):
        check_solver_compatibility(cfg)
    cfg.solver.adaptive = True
    cfg.solver.tableau = "dp5"
    validate_config(cfg)
    check_solver_compatibility(cfg)
    run = SimulationController(cfg)
    run.state.psi = cp.ones_like(run.state.psi)
    assert run.solver._cuda(run.reservoir) is None
    report = run.solver.step(run.model, run.state, cfg.solver.dt)
    assert report.accepted


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["ifrk-fft-cuda", "split-step-fft-cuda"])
@pytest.mark.parametrize("cuda_error", [False, True])
def test_graph_failure_classification_and_state_recovery(monkeypatch, method, cuda_error):
    if not has_cuda_device():
        pytest.skip("CUDA device unavailable")
    import cupy as cp
    from cupy.cuda.runtime import CUDARuntimeError

    cfg = _gpu_config(method=method, graphs=True)
    run = SimulationController(cfg)
    run.state.psi = cp.ones_like(run.state.psi)
    before = _snapshot(run)
    if method == "ifrk-fft-cuda":
        target = run.solver._cuda(run.reservoir)
        graph_name = "_graph"
    else:
        target = run.solver
        graph_name = "_graph_for"

    def fail_capture(*args, **kwargs):
        if cuda_error:
            raise CUDARuntimeError(1)
        raise RuntimeError("injected non-CUDA failure")

    monkeypatch.setattr(target, graph_name, fail_capture)
    if cuda_error:
        reference_cfg = _gpu_config(method=method, graphs=False)
        reference = SimulationController(reference_cfg)
        reference.state.psi = cp.ones_like(reference.state.psi)
        reference.solver.advance(reference.model, reference.state, 4)
        with pytest.warns(RuntimeWarning, match="CUDA graphs unavailable"):
            run.solver.advance(run.model, run.state, 4)
        actual = _snapshot(run)
        expected = _snapshot(reference)
        np.testing.assert_allclose(actual[0], expected[0], rtol=2e-12, atol=2e-12)
        for whole, single in zip(actual[1], expected[1]):
            np.testing.assert_allclose(whole, single, rtol=2e-12, atol=2e-12)
        assert actual[2:] == expected[2:]
        assert target._graphs_failed
    else:
        with pytest.raises(RuntimeError, match="injected non-CUDA failure"):
            run.solver.advance(run.model, run.state, 4)
        actual = _snapshot(run)
        np.testing.assert_array_equal(actual[0], before[0])
        for whole, original in zip(actual[1], before[1]):
            np.testing.assert_array_equal(whole, original)
        assert actual[2:] == before[2:]
        assert not target._graphs_failed
