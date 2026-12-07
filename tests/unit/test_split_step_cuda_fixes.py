"""Regressions for CUDA split-step batch indexing and spinor dispatch."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from polarism import Config, SimulationController
from polarism.compute_engine import has_cuda_device
from polarism.model_terms import CudaSnippet
from polarism.simulation_state import SimulationState
from polarism.solver.split_step_fft_cuda_solver import (
    SplitStepFFTCudaSolver, _feature_source, kernel_source,
)


def _config(spinor=False, graphs=False):
    cfg = Config()
    cfg.grid.nx = cfg.grid.ny = 8
    cfg.grid.lx = cfg.grid.ly = 8.0
    cfg.solver.method = "split-step-fft-cuda"
    cfg.solver.precision = "double"
    cfg.solver.dt = 0.001
    cfg.solver.total_time = 0.002
    cfg.solver.cuda_graphs = graphs
    cfg.compute_engine.use_gpu = True
    cfg.noise.initial = "none"
    cfg.noise.enabled = False
    cfg.result.save_results = False
    cfg.reservoir.reservoir_type = "single"
    if spinor:
        cfg.physics.spin = "spinor"
        cfg.reservoir.components = 2
        cfg.physics.R = 0.1
        cfg.physics.g_C = 0.15
        cfg.physics.alpha_2 = -0.07
    return cfg


def test_feature_kernel_keeps_member_physics():
    term = SimpleNamespace(category="energy", cuda=CudaSnippet("alpha * rho", (("double", "alpha"),)))
    fields = ("hbar", "g_C", "g_R", "g_I", "R", "gamma_C",
              "gamma_R", "gamma_I", "gamma_A", "R_IA", "R_AI", "kappa")
    source = _feature_source(kernel_source("double", "single", True, fields),
                             "double", True, (term,), True, True)
    call = source.split("    nonlinear(&re, &im, a, b, local_vr, local_vi, ", 1)[1].split(";", 1)[0]
    assert "inv_hbar_member, gC_member, gR_member, gI_member, R_member, gammaC_member" in call
    assert source.count("inv_hbar_member*drive_scale") == 4
    assert "extra_energy*inv_hbar_member*dt" in source
    assert "vr[j % potential_n]" not in call


def test_batched_plain_kernel_indexes_member_potential():
    source = kernel_source("double", "single", True)
    assert "int potential_n)" in source
    assert "vr[j % potential_n]" in source
    assert "vi[j % potential_n]" in source


def test_named_reservoir_does_not_enter_spinor_fast_path():
    solver = object.__new__(SplitStepFFTCudaSolver)
    solver._spinor_table = object()
    SingleReservoir = type("SingleReservoir", (), {})
    model = SimpleNamespace(terms=(), reservoir=SingleReservoir())
    assert not solver._spinor_fast_supported(model)


def test_spinor_batched_term_argument_size_checked():
    solver = object.__new__(SplitStepFFTCudaSolver)
    solver.xp = np
    solver._spinor = True
    solver._shape = (2, 2, 8, 8)
    solver._spatial_n = 64
    solver._n = 128
    solver._real_dtype = np.float64
    solver._scalar = np.float64
    solver.batch_physics = SimpleNamespace(members=2)
    term = SimpleNamespace(
        cuda=CudaSnippet("value", (("const {REAL}*", "value", "batched"),)),
        cuda_values=lambda: {"value": np.ones((2, 1, 8, 8))},
    )
    solver._model_features = SimpleNamespace(
        terms=(term,), drive=None, time_dependent_potential=False,
        grid=SimpleNamespace(X=np.zeros((8, 8)), Y=np.zeros((8, 8)), ndim=2),
    )
    with pytest.raises(ValueError, match="requires 256 values; got 128"):
        solver._prepare_features()


def test_spinor_potential_cache_invalidated_on_shape_change():
    solver = object.__new__(SplitStepFFTCudaSolver)
    solver.xp = np
    solver._spinor = True
    solver._spinor_res_components = 2
    solver._real_dtype = np.float64
    solver._scalar = np.float64
    solver._spatial_n = 64
    solver._shape = (1, 2, 8, 8)
    solver._batched = True
    solver._has_features = False
    solver._graph_cache = {}
    solver._potential_cached = None
    potential = np.ones((1, 2, 8, 8))
    assert solver._potential(potential)[0].size == 128
    state = SimpleNamespace(field_k=None, field=np.zeros((2, 2, 8, 8)), batched=True)
    solver._activate_shape(state)
    assert solver._potential(potential)[0].size == 256


@pytest.mark.gpu
@pytest.mark.parametrize("graphs", [False, True])
def test_member_potential_without_features_matches_separate(graphs):
    if not has_cuda_device():
        pytest.skip("CUDA device unavailable")
    import cupy as cp

    cfg = _config(graphs=graphs)
    cfg.potential.potential_type = "double-well-supergaussian"
    members = [{"potential.V1": -0.02}, {"potential.V1": -0.04}]
    batch = SimulationController(cfg, members=members)
    batch.run()
    for index, overrides in enumerate(members):
        separate = SimulationController(cfg, members=[overrides])
        separate.run()
        np.testing.assert_allclose(cp.asnumpy(batch.state.psi[index]),
                                   cp.asnumpy(separate.state.psi), rtol=1e-10, atol=1e-12)


@pytest.mark.gpu
def test_named_reservoir_spinor_step_does_not_recurse():
    if not has_cuda_device():
        pytest.skip("CUDA device unavailable")
    from polarism.reservoir.single_reservoir import SingleReservoir as BuiltinSingleReservoir

    run = SimulationController(_config(spinor=True))
    SingleReservoir = type("SingleReservoir", (BuiltinSingleReservoir,), {})
    run.reservoir.__class__ = SingleReservoir
    run.solver.step(run.model, run.state)
    assert run.state.step == 1


@pytest.mark.gpu
@pytest.mark.parametrize("fallback", [False, True])
def test_spinor_batch_size_mismatch_raises(fallback):
    if not has_cuda_device():
        pytest.skip("CUDA device unavailable")
    import cupy as cp

    cfg = _config(spinor=True)
    if fallback:
        cfg.boundary_condition.absorption = "mask"
        cfg.boundary_condition.strength = 0
    run = SimulationController(cfg)
    state = SimulationState(run.grid, precision=cfg.solver.precision, batch_size=2,
                            components=2)
    state.field = cp.concatenate((run.state.field, run.state.field))
    with pytest.raises(ValueError, match="Spinor state batch size 2"):
        run.solver.step(run.model, state)


@pytest.mark.gpu
def test_spinor_mask_fallback_matches_fast_step():
    if not has_cuda_device():
        pytest.skip("CUDA device unavailable")
    import cupy as cp

    cfg = _config(spinor=True)
    cfg.solver.total_time = cfg.solver.dt
    fast = SimulationController(cfg)
    mask_cfg = deepcopy(cfg)
    mask_cfg.boundary_condition.absorption = "mask"
    mask_cfg.boundary_condition.strength = 0
    fallback = SimulationController(mask_cfg)
    initial = np.stack((np.exp(0.3j * np.arange(64).reshape(8, 8)),
                        0.4 * np.exp(-0.2j * np.arange(64).reshape(8, 8))))
    fast.set_initial_state(cp.asarray(initial))
    fallback.set_initial_state(cp.asarray(initial))
    assert fast.solver._spinor_fast_supported(fast.model)
    assert not fallback.solver._spinor_fast_supported(fallback.model)
    fast.solver.step(fast.model, fast.state)
    fallback.solver.step(fallback.model, fallback.state)
    np.testing.assert_allclose(cp.asnumpy(fallback.state.psi), cp.asnumpy(fast.state.psi),
                               rtol=1e-10, atol=1e-10)
    for actual, expected in zip(fallback.reservoir.get_state(), fast.reservoir.get_state()):
        np.testing.assert_allclose(cp.asnumpy(actual), cp.asnumpy(expected),
                                   rtol=1e-10, atol=1e-10)

