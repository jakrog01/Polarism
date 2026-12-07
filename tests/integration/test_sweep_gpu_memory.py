from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from polarism import Config, SimulationController, Sweep, load_results

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu

METHODS = ("rk4-cuda", "split-step-fft-cuda", "ifrk-fft-cuda")


def gpu_config(method, n=128, precision="double"):
    cfg = Config()
    cfg.grid.nx = n
    cfg.grid.ny = n
    cfg.solver.method = method
    cfg.solver.precision = precision
    cfg.solver.total_time = 0.004
    cfg.noise.seed = 7
    cfg.laser.laser_type = "continuous-gaussian"
    cfg.compute_engine.use_gpu = True
    cfg.result.save_results = False
    return cfg


def clear_pool():
    cp.fft.config.get_plan_cache().clear()
    cp.get_default_memory_pool().free_all_blocks()


def peak_bytes(cfg, size):
    cfg = copy.deepcopy(cfg)
    cfg.result.save_results = False
    members = [{"laser.P0": 0.1 + 0.01 * i} for i in range(size)]
    clear_pool()
    pool = cp.get_default_memory_pool()
    before = pool.total_bytes()
    controller = SimulationController(cfg, members=members)
    controller.solver.advance(controller.model, controller.state, 4)
    cp.cuda.Stream.null.synchronize()
    peak = pool.total_bytes() - before
    del controller
    clear_pool()
    return peak


@pytest.mark.parametrize("method", METHODS)
def test_two_point_model_is_not_optimistic(method):
    cfg = gpu_config(method)
    b1, b2 = peak_bytes(cfg, 1), peak_bytes(cfg, 2)
    per_member = max(b2 - b1, 1)
    for size in (4, 8, 16):
        predicted = b1 + (size - 1) * per_member
        actual = peak_bytes(cfg, size)
        print(f"{method} n={size}: actual={actual / 2**20:.1f} MiB "
              f"predicted={predicted / 2**20:.1f} MiB ratio={actual / predicted:.3f}")
        assert actual <= 1.1 * predicted


@pytest.mark.parametrize("save_results", [False, True])
def test_real_pool_oom_splits_and_matches(tmp_path, monkeypatch, save_results):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    values = [0.2, 0.3, 0.4, 0.5, 0.6]
    cfg = gpu_config("rk4-cuda")
    if save_results:
        cfg.result.save_results = True
        cfg.result.save_hdf5 = True
        cfg.result.save_psi = True
        cfg.result.save_every = cfg.solver.dt * 2
    else:
        cfg.checkpoint.every = cfg.solver.dt * 2
    cfg.sweep.batch_size = 2
    cfg.result.output_directory = str(tmp_path / "baseline")
    baseline = Sweep(cfg, {"laser.P0": values}).run()
    if save_results:
        with baseline:
            expected = [baseline.member(i).fields["psi"][:].copy() for i in range(5)]
    else:
        expected = [member["psi"] for member in baseline]

    b2, b4 = peak_bytes(cfg, 2), peak_bytes(cfg, 4)
    pool = cp.get_default_memory_pool()
    clear_pool()
    pool.set_limit(size=pool.total_bytes() + (b2 + 3 * b4) // 4)
    try:
        cfg.sweep.batch_size = 4
        cfg.result.output_directory = str(tmp_path / "split")
        sweep = Sweep(cfg, {"laser.P0": values})
        result = sweep.run()
    finally:
        pool.set_limit(size=0)
        clear_pool()

    manifest = json.loads((sweep.run_directory / "sweep.json").read_text())
    print("batch sizes after split:", manifest["batch_sizes"])
    assert manifest["batch_sizes"][0] < 4
    assert sum(manifest["batch_sizes"]) == 5
    for batch_index in range(len(manifest["batches"])):
        assert (sweep.run_directory / f"batch_{batch_index:03d}" / "complete").exists()
    if save_results:
        with result:
            actual = [result.member(i).fields["psi"][:] for i in range(5)]
        with load_results(sweep.run_directory) as reread:
            assert len(reread.parameters) == 5
    else:
        actual = [member["psi"] for member in result]
    for got, want in zip(actual, expected):
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14)


def test_single_member_oom_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cfg = gpu_config("rk4-cuda")
    cfg.sweep.batch_size = 1
    cfg.result.output_directory = str(tmp_path / "out")
    pool = cp.get_default_memory_pool()
    clear_pool()
    pool.set_limit(size=pool.total_bytes() + (1 << 16))
    try:
        with pytest.raises(RuntimeError, match="exceeds available device memory"):
            Sweep(cfg, {"laser.P0": [0.2, 0.3]}).run()
    finally:
        pool.set_limit(size=0)
        clear_pool()


def test_autotuned_limit_fits_and_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cfg = gpu_config("rk4-cuda", n=256)
    cfg.sweep.memory_fraction = 0.05
    cfg.result.output_directory = str(tmp_path / "out")
    sweep = Sweep(cfg, {"laser.P0": list(np.linspace(0.1, 0.9, 24))})
    size = sweep._gpu_batch_size(cfg, [{"laser.P0": v} for v in np.linspace(0.1, 0.9, 24)])
    free, _ = cp.cuda.runtime.memGetInfo()
    print(f"autotuned size={size}, 5% of free={0.05 * free / 2**20:.0f} MiB, "
          f"peak at size={peak_bytes(cfg, size) / 2**20:.1f} MiB")
    assert 1 <= size <= 24
    assert peak_bytes(cfg, size) <= 0.05 * free * 1.1
    results = sweep.run()
    assert len(results) == 24


@pytest.mark.parametrize("code,splits", [(2, True), (5, False)])
def test_cufft_alloc_failure_splits_and_other_errors_propagate(tmp_path, monkeypatch, code, splits):
    import polarism.sweep as sweep_module

    cp.fft.fft(cp.ones(8))
    from cupy.cuda import cufft

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    original_run = sweep_module.SimulationController.run

    def fail_above_two(self):
        if len(self._member_indices) > 2:
            raise cufft.CuFFTError(code)
        return original_run(self)

    monkeypatch.setattr(sweep_module.SimulationController, "run", fail_above_two)
    cfg = gpu_config("rk4-cuda", n=32)
    cfg.sweep.batch_size = 4
    cfg.checkpoint.every = cfg.solver.dt * 2
    cfg.result.output_directory = str(tmp_path / "out")
    sweep = Sweep(cfg, {"laser.P0": [0.2, 0.3, 0.4, 0.5, 0.6]})
    if splits:
        assert len(sweep.run()) == 5
        manifest = json.loads((sweep.run_directory / "sweep.json").read_text())
        assert manifest["batch_sizes"] == [2, 2, 1]
    else:
        with pytest.raises(cufft.CuFFTError):
            sweep.run()
