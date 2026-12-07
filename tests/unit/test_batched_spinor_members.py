"""Spinor GPU batches whose members differ only in the noise seed."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from polarism.compute_engine import has_cuda_device
from polarism.simulation_controller import SimulationController
from tests.unit.test_absorber_noise import noise_config

SEEDS = (11, 12, 13)


def spinor_config(method):
    cfg = noise_config()
    cfg.compute_engine.use_gpu = True
    cfg.grid.nx = 64
    cfg.grid.lx = 12.8
    cfg.physics.spin = "spinor"
    cfg.solver.method = method
    cfg.solver.total_time = 20 * cfg.solver.dt
    return cfg


@pytest.mark.gpu
@pytest.mark.parametrize("method", ("rk4-cuda", "ifrk-fft-cuda", "split-step-fft-cuda"))
def test_seed_only_batch_matches_single_runs(method, use_gpu):
    if not use_gpu or not has_cuda_device():
        pytest.skip("CUDA device unavailable")
    import cupy as cp

    cfg = spinor_config(method)
    batched = SimulationController(cfg, members=[{"noise.seed": seed} for seed in SEEDS])
    batched.run()
    field = cp.asnumpy(batched.state.field)
    assert np.all(np.isfinite(field))
    assert field.shape[:2] == (len(SEEDS), 2)
    for index, seed in enumerate(SEEDS):
        single_cfg = deepcopy(cfg)
        single_cfg.noise.seed = seed
        single = SimulationController(single_cfg)
        single.run()
        np.testing.assert_allclose(
            field[index], cp.asnumpy(single.state.field)[0], rtol=1e-9, atol=1e-12)
