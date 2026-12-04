"""Batched runs in which no member has a laser."""
from __future__ import annotations

import numpy as np
import pytest

import polarism as ps
from polarism import SimulationController


def _config(tmp_path, ndim):
    """Build a tiny noisy config whose laser file lists no lasers.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory receiving the empty laser file.
    ndim : int
        Spatial dimension, 1 or 2.

    Returns
    -------
    Config
        Configuration with ``laser.mode='multiple'`` and an empty laser list.
    """
    laser_file = tmp_path / "none.yaml"
    laser_file.write_text("lasers: []\n")
    cfg = ps.Config()
    cfg.grid.ndim = ndim
    cfg.grid.nx = 16
    cfg.grid.ny = 16
    cfg.grid.lx = 16.0
    cfg.grid.ly = 16.0
    cfg.solver.dt = 0.01
    cfg.solver.total_time = 0.05
    cfg.noise.enabled = True
    cfg.laser.mode = "multiple"
    cfg.laser.config_file = str(laser_file)
    return cfg


@pytest.mark.parametrize("ndim", [1, 2])
def test_batched_pump_without_lasers_is_a_zero_array(tmp_path, ndim) -> None:
    """The pump of laserless members is an array, not the integer 0."""
    members = [{"noise.seed": seed} for seed in range(3)]
    run = SimulationController(_config(tmp_path, ndim), members=members)
    pump = run.pump_field(0.0)
    assert isinstance(pump, np.ndarray)
    assert pump.shape == (3, 1, *run.grid.X.shape)
    assert not pump.any()
    run._record_results(0.0)
    run.run()
