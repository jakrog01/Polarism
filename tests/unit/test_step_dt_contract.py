"""Fixed and adaptive solver step interval contracts."""

import numpy as np
import pytest

from polarism import Config, SimulationController
from polarism.compute_engine import has_cuda_device


CPU_METHODS = ("rk4-fdm", "rk4-fdm-fused", "rk4-cuda", "split-step-fft",
               "etd-rk2", "ip-rk4", "ifrk-fft-cuda", "ifrk4-fft-cuda")
GPU_METHODS = ("rk4-cuda", "split-step-fft-cuda", "ifrk-fft-cuda")


def config(method, gpu=False, spinor=False):
    cfg = Config()
    cfg.grid.nx = 8
    cfg.grid.ny = 8
    cfg.solver.method = method
    cfg.solver.total_time = 0.003
    cfg.compute_engine.use_gpu = gpu
    cfg.noise.initial = "complex_gaussian_zero_mean"
    cfg.noise.seed = 7
    if spinor:
        cfg.physics.spin = "spinor"
    return cfg


def host(array):
    return np.array(array.get() if hasattr(array, "get") else array, copy=True)


def snapshot(controller):
    state = controller.state
    return (host(state.field), tuple(host(field) for field in controller.reservoir.get_state()),
            state.t, state.step)


def assert_same(left, right):
    assert np.array_equal(left[0], right[0])
    assert len(left[1]) == len(right[1])
    for a, b in zip(left[1], right[1]):
        assert np.array_equal(a, b)
    assert left[2:] == right[2:]


@pytest.mark.parametrize("method", CPU_METHODS)
def test_cpu_fixed_step_none_equals_configured(method):
    cfg = config(method)
    implicit = SimulationController(cfg)
    explicit = SimulationController(cfg)
    implicit.solver.step(implicit.model, implicit.state)
    explicit.solver.step(explicit.model, explicit.state, cfg.solver.dt)
    assert_same(snapshot(implicit), snapshot(explicit))


@pytest.mark.parametrize("method", CPU_METHODS)
def test_cpu_fixed_step_rejects_wrong_dt_without_mutation(method):
    cfg = config(method)
    controller = SimulationController(cfg)
    before = snapshot(controller)
    with pytest.raises(ValueError, match=type(controller.solver).__name__):
        controller.solver.step(controller.model, controller.state, 2 * cfg.solver.dt)
    assert_same(snapshot(controller), before)


def test_adaptive_step_requires_dt():
    cfg = config("ifrk-fft-cuda")
    cfg.solver.adaptive = True
    cfg.solver.tableau = "dp5"
    controller = SimulationController(cfg)
    before = snapshot(controller)
    with pytest.raises(ValueError, match="requires dt"):
        controller.solver.step(controller.model, controller.state)
    assert_same(snapshot(controller), before)


@pytest.mark.gpu
@pytest.mark.parametrize("method", GPU_METHODS)
def test_gpu_fixed_step_contract(method):
    if not has_cuda_device():
        pytest.skip("CUDA device unavailable")
    cfg = config(method, gpu=True)
    implicit = SimulationController(cfg)
    explicit = SimulationController(cfg)
    implicit.solver.step(implicit.model, implicit.state)
    explicit.solver.step(explicit.model, explicit.state, cfg.solver.dt)
    assert_same(snapshot(implicit), snapshot(explicit))
    before = snapshot(implicit)
    with pytest.raises(ValueError, match=type(implicit.solver).__name__):
        implicit.solver.step(implicit.model, implicit.state, 2 * cfg.solver.dt)
    assert_same(snapshot(implicit), before)


@pytest.mark.gpu
def test_gpu_spinor_rk4_rejects_wrong_dt_without_mutation():
    if not has_cuda_device():
        pytest.skip("CUDA device unavailable")
    cfg = config("rk4-cuda", gpu=True, spinor=True)
    controller = SimulationController(cfg)
    before = snapshot(controller)
    with pytest.raises(ValueError, match=type(controller.solver).__name__):
        controller.solver.step(controller.model, controller.state, 2 * cfg.solver.dt)
    assert_same(snapshot(controller), before)
