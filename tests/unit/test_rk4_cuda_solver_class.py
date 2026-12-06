"""Regression checks for CUDA RK4 solver state and graph ownership."""
from copy import deepcopy

import numpy as np
import pytest

from polarism import SimulationController
from polarism.compute_engine import has_cuda_device
from polarism.simulation_state import SimulationState
from tests.unit.conftest import small_config
from tests.unit.test_spin_8c import _config, _initial


def _gpu():
    if not has_cuda_device():
        pytest.skip("CUDA device unavailable")
    import cupy as cp
    return cp


def _spinor_controller(config):
    cp = _gpu()
    current = deepcopy(config)
    current.compute_engine.use_gpu = True
    run = SimulationController(current)
    run.set_initial_state(cp.asarray(_initial(run.grid, np.complex128)))
    return run


def _spinor_result(run):
    cp = _gpu()
    return (cp.asnumpy(run.state.field),
            tuple(cp.asnumpy(item) for item in run.reservoir.get_state()))


def _advance_steps(run, count):
    for _ in range(count):
        run.solver.step(run.model, run.state, run.cfg.solver.dt)


@pytest.mark.gpu
def test_spinor_published_arrays_survive_steps_and_graphs():
    cp = _gpu()
    cfg = _config("rk4-cuda", graphs=True)
    cfg.grid.nx = cfg.grid.ny = 32
    run = _spinor_controller(cfg)
    _advance_steps(run, 1)
    field = run.state.field
    reservoirs = run.reservoir.get_state()
    saved_field = field.copy()
    saved_reservoirs = tuple(item.copy() for item in reservoirs)
    _advance_steps(run, 3)
    run.solver.advance(run.model, run.state, 4)
    run.solver.advance(run.model, run.state, 4)
    assert run.solver._spinor_graphs
    assert not run.solver._spinor_graphs_failed
    cp.testing.assert_array_equal(field, saved_field)
    for actual, expected in zip(reservoirs, saved_reservoirs):
        cp.testing.assert_array_equal(actual, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("reservoir_type", ("single", "double"))
def test_spinor_mask_is_deterministic_and_matches_fdm(reservoir_type):
    cp = _gpu()
    cfg = _config("rk4-cuda", graphs=False)
    cfg.grid.nx = cfg.grid.ny = 32
    cfg.grid.lx = cfg.grid.ly = 40.0
    cfg.boundary_condition.absorption = "mask"
    cfg.reservoir.reservoir_type = reservoir_type
    runs = []
    for _ in range(3):
        run = _spinor_controller(cfg)
        _advance_steps(run, 6)
        runs.append(_spinor_result(run))
    for field, reservoirs in runs[1:]:
        np.testing.assert_array_equal(field, runs[0][0])
        for actual, expected in zip(reservoirs, runs[0][1]):
            np.testing.assert_array_equal(actual, expected)
    reference = deepcopy(cfg)
    reference.solver.method = "rk4-fdm"
    reference.compute_engine.use_gpu = False
    cpu = SimulationController(reference)
    cpu.set_initial_state(_initial(cpu.grid, np.complex128))
    _advance_steps(cpu, 6)
    np.testing.assert_allclose(runs[0][0], cpu.state.field, rtol=2e-8, atol=2e-8)
    for actual, expected in zip(runs[0][1], cpu.reservoir.get_state()):
        np.testing.assert_allclose(actual, cp.asnumpy(expected) if hasattr(expected, "get")
                                   else expected, rtol=2e-8, atol=2e-8)


@pytest.mark.gpu
@pytest.mark.parametrize("change", ("potential", "pump"))
def test_spinor_graph_rebuilds_after_static_input_replacement(change):
    cp = _gpu()
    cfg = _config("rk4-cuda", graphs=True)
    cfg.grid.nx = cfg.grid.ny = 32
    outputs = []
    keys = []
    for graphs in (True, False):
        current = deepcopy(cfg)
        current.solver.cuda_graphs = graphs
        run = _spinor_controller(current)
        run.solver.advance(run.model, run.state, 4)
        if graphs:
            keys.append(set(run.solver._spinor_graphs))
            assert len(keys[0]) == 1
        if change == "potential":
            run.model.potential = cp.full_like(run.model.potential, 0.3)
        else:
            laser = run.model.pump.lasers[0]
            laser._spatial_envelope = cp.full_like(laser._spatial_envelope, 0.2)
        run.solver.advance(run.model, run.state, 4)
        outputs.append(_spinor_result(run))
        if graphs:
            keys.append(set(run.solver._spinor_graphs))
            assert len(keys[1]) == 1
            assert keys[0] != keys[1]
            assert not run.solver._spinor_graphs_failed
    np.testing.assert_allclose(outputs[0][0], outputs[1][0], rtol=0, atol=2e-8)
    for actual, expected in zip(outputs[0][1], outputs[1][1]):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-8)


@pytest.mark.gpu
def test_spinor_batch_mismatch_rejected_before_launch():
    cp = _gpu()
    cfg = _config("rk4-cuda", graphs=True)
    run = _spinor_controller(cfg)
    run.solver.batch_physics.members = None
    state = SimulationState(run.grid, precision=cfg.solver.precision, batch_size=2,
                            components=2)
    state.field = cp.concatenate((run.state.field, run.state.field))
    with pytest.raises(ValueError, match="CUDA constants were allocated for 1"):
        run.solver.step(run.model, state, cfg.solver.dt)
    with pytest.raises(ValueError, match="CUDA constants were allocated for 1"):
        run.solver.advance(run.model, state, 4)


@pytest.mark.gpu
@pytest.mark.parametrize("spinor", (False, True))
@pytest.mark.parametrize("cuda_error", (False, True))
def test_graph_failure_classification_and_state_recovery(spinor, cuda_error):
    cp = _gpu()
    from cupy.cuda.runtime import CUDARuntimeError

    if spinor:
        cfg = _config("rk4-cuda", graphs=True)
        cfg.grid.nx = cfg.grid.ny = 32
        run = _spinor_controller(cfg)
        failure_flag = "_spinor_graphs_failed"
    else:
        cfg = small_config()
        cfg.grid.nx = cfg.grid.ny = 8
        cfg.noise.initial = "none"
        cfg.noise.enabled = False
        cfg.solver.method = "rk4-cuda"
        cfg.solver.cuda_graphs = True
        cfg.compute_engine.use_gpu = True
        run = SimulationController(cfg)
        failure_flag = "_graphs_failed"
    original_field = run.state.field.copy()
    original_reservoir = tuple(item.copy() for item in run.reservoir.get_state())
    expected = None
    if cuda_error:
        reference = _spinor_controller(cfg) if spinor else SimulationController(cfg)
        _advance_steps(reference, 4)
        expected = (_gpu().asnumpy(reference.state.field),
                    tuple(_gpu().asnumpy(item) for item in reference.reservoir.get_state()))

    class _FailingCaptureStream:
        def __init__(self):
            self.stream = cp.cuda.Stream(non_blocking=True)

        def __enter__(self):
            return self.stream.__enter__()

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def synchronize(self):
            self.stream.synchronize()

        def begin_capture(self):
            if cuda_error:
                raise CUDARuntimeError(1)
            raise RuntimeError("injected non-CUDA failure")

        def end_capture(self):
            return self.stream.end_capture()

    if spinor:
        run.solver._spinor_graph_stream = _FailingCaptureStream()
        run.solver._spinor_graph_scales = cp.empty(64 * 3, run.solver._spinor_real)
        run.solver._spinor_graph_times = cp.empty(64 * 3, run.solver._spinor_real)
    else:
        run.solver._ensure_advance_buffers()
        run.solver._advance_stream = _FailingCaptureStream()
    if cuda_error:
        with pytest.warns(RuntimeWarning, match="CUDA graphs unavailable"):
            run.solver.advance(run.model, run.state, 4)
        np.testing.assert_array_equal(_gpu().asnumpy(run.state.field), expected[0])
        for actual, wanted in zip(run.reservoir.get_state(), expected[1]):
            np.testing.assert_array_equal(_gpu().asnumpy(actual), wanted)
        assert getattr(run.solver, failure_flag)
    else:
        with pytest.raises(RuntimeError, match="injected non-CUDA failure"):
            run.solver.advance(run.model, run.state, 4)
        assert not getattr(run.solver, failure_flag)
        np.testing.assert_array_equal(_gpu().asnumpy(run.state.field),
                                      _gpu().asnumpy(original_field))
        for actual, wanted in zip(run.reservoir.get_state(), original_reservoir):
            np.testing.assert_array_equal(_gpu().asnumpy(actual), _gpu().asnumpy(wanted))
