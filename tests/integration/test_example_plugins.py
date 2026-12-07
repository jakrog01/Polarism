"""Exercise the documented plugin examples through the public controller."""

from __future__ import annotations

import sys
import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from polarism import Config, SimulationController
from polarism.compute_engine import compute_engine
from polarism.boundary_conditions.absorption.absorption_registry import available_absorptions
from polarism.grid.grid_registry import available_grids
from polarism.laser.laser_registry import available_lasers
from polarism.plugins import load_plugins
from polarism.potential.potential_registry import available_potentials
from polarism.reservoir.reservoir_registry import available_reservoirs
from polarism.results.observable_registry import available_observables
from polarism.results.storage import available_storages
from polarism.solver.solver_registry import available_solvers


@pytest.fixture
def example_plugins(tmp_path, monkeypatch):
    """Load every example and restore Python import and registry state."""
    root = Path(__file__).resolve().parents[2] / "examples" / "plugins"
    shutil.copytree(root / "polarism_plugins", tmp_path / "polarism_plugins")
    monkeypatch.setattr(sys, "path", list(sys.path))
    registries = (
        available_absorptions,
        available_grids,
        available_lasers,
        available_potentials,
        available_reservoirs,
        available_solvers,
        available_storages,
        available_observables,
    )
    snapshots = [dict(registry) for registry in registries]
    engine_state = (compute_engine.xp, compute_engine.use_gpu, compute_engine.config)
    loaded = load_plugins(tmp_path)
    assert len(loaded) == 8
    yield
    for name in list(sys.modules):
        if name == "polarism_plugins" or name.startswith("polarism_plugins."):
            del sys.modules[name]
    for registry, snapshot in zip(registries, snapshots):
        registry.clear()
        registry.update(snapshot)
    compute_engine.xp, compute_engine.use_gpu, compute_engine.config = engine_state


@pytest.mark.parametrize("component", [
    "laser", "potential", "reservoir", "solver", "grid", "absorption",
])
def test_example_component_runs_on_cpu(example_plugins, component):
    cfg = Config()
    cfg.grid.nx = cfg.grid.ny = 8
    cfg.grid.lx = cfg.grid.ly = 16.0
    cfg.laser.laser_type = "continuous-gaussian"
    cfg.laser.P0 = 0.02
    cfg.laser.sigma_space = 3.0
    cfg.reservoir.reservoir_type = "single"
    cfg.solver.method = "rk4-fdm"
    cfg.solver.dt = 0.001
    cfg.solver.total_time = 0.002
    cfg.result.save_results = False
    cfg.noise.seed = 42

    if component == "laser":
        cfg.laser.laser_type = "example-ring"
        cfg.laser.extra = {"ring_radius": 4.0}
    elif component == "potential":
        cfg.potential.potential_type = "example-parabolic-trap"
        cfg.potential.V1 = 0.001
    elif component == "reservoir":
        cfg.reservoir.reservoir_type = "example-slow-single"
        cfg.reservoir.extra = {"decay_factor": 0.5}
    elif component == "solver":
        cfg.solver.method = "example-midpoint-fdm"
    elif component == "grid":
        cfg.grid.grid_type = "example-labelled-periodic"
        cfg.grid.extra = {"label": "test"}
    else:
        cfg.boundary_condition.absorption = "example-soft-edge"

    controller = SimulationController(cfg)
    controller.run()
    assert np.all(np.isfinite(controller.state.psi))
    assert np.all(np.isfinite(controller.reservoir.get_reservoir_density()))
    if component == "grid":
        assert controller.grid.label == "test"


def _comparison_config():
    cfg = Config()
    cfg.grid.nx = cfg.grid.ny = 12
    cfg.grid.lx = cfg.grid.ly = 24.0
    cfg.laser.laser_type = "continuous-gaussian"
    cfg.laser.P0 = 0.02
    cfg.laser.sigma_space = 4.0
    cfg.reservoir.reservoir_type = "single"
    cfg.solver.method = "rk4-fdm"
    cfg.solver.dt = 0.001
    cfg.solver.total_time = 0.005
    cfg.noise.seed = 42
    return cfg


def test_midpoint_solver_agrees_with_rk4_for_short_run(example_plugins):
    reference = _comparison_config()
    candidate = deepcopy(reference)
    candidate.solver.method = "example-midpoint-fdm"

    rk4 = SimulationController(reference)
    rk4.run()
    midpoint = SimulationController(candidate)
    midpoint.run()

    np.testing.assert_allclose(midpoint.state.psi, rk4.state.psi, rtol=1e-3, atol=1e-6)
    np.testing.assert_allclose(
        midpoint.reservoir.get_reservoir_density(),
        rk4.reservoir.get_reservoir_density(), rtol=1e-3, atol=1e-6,
    )


@pytest.mark.parametrize("method", ["rk4-fdm", "split-step-fft"])
@pytest.mark.parametrize("diffusion", [0.0, 0.02])
def test_neutral_plugin_reservoir_matches_builtin(example_plugins, method, diffusion):
    reference = _comparison_config()
    reference.solver.method = method
    reference.physics.reservoir_diffusion_R = diffusion
    candidate = deepcopy(reference)
    candidate.reservoir.reservoir_type = "example-slow-single"
    candidate.reservoir.extra = {"decay_factor": 1.0}

    builtin = SimulationController(reference)
    builtin.run()
    plugin = SimulationController(candidate)
    plugin.run()

    np.testing.assert_allclose(plugin.state.psi, builtin.state.psi, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        plugin.reservoir.get_reservoir_density(),
        builtin.reservoir.get_reservoir_density(), rtol=1e-10, atol=1e-12,
    )


def test_example_format_and_observable_run(example_plugins, tmp_path):
    import csv

    cfg = _comparison_config()
    cfg.result.save_results = True
    cfg.result.formats = ("example-scalar-csv",)
    cfg.result.observables = ("example-center-x",)
    cfg.result.output_directory = str(tmp_path)
    cfg.result.batch_size = 2
    controller = SimulationController(cfg)
    controller.run()

    path = controller.storage_visitor.output_dir / "scalars.csv"
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    assert "center_x" in rows[0]
    assert all(np.isfinite(float(row["center_x"])) for row in rows)


def test_ring_laser_profile_and_required_radius(example_plugins):
    cfg = _comparison_config()
    cfg.grid.nx = cfg.grid.ny = 8
    cfg.grid.lx = cfg.grid.ly = 16.0
    cfg.laser.laser_type = "example-ring"
    cfg.laser.extra = {"ring_radius": 4.0}
    cfg.laser.sigma_space = 2.0
    controller = SimulationController(cfg)
    pump = controller.pump_field(0.0)
    radius = np.sqrt(controller.grid.X**2 + controller.grid.Y**2)
    expected = cfg.laser.P0 * np.exp(-0.5 * ((radius - 4.0) / 2.0) ** 2)
    np.testing.assert_allclose(pump, expected)
    assert pump.max() > pump[4, 4]

    cfg.laser.extra = {}
    with pytest.raises(KeyError, match="ring_radius"):
        SimulationController(cfg)
    cfg.laser.extra = {"ring_radius": -1.0}
    with pytest.raises(ValueError, match="ring_radius"):
        SimulationController(cfg)


def test_parabolic_trap_values(example_plugins):
    cfg = _comparison_config()
    cfg.potential.potential_type = "example-parabolic-trap"
    cfg.potential.V1 = 0.01
    controller = SimulationController(cfg)
    expected = cfg.potential.V1 * (controller.grid.X**2 + controller.grid.Y**2)
    np.testing.assert_allclose(controller.potential, expected)


def test_soft_edge_mask_and_loss_rate(example_plugins):
    cfg = _comparison_config()
    cfg.boundary_condition.absorption = "example-soft-edge"
    cfg.boundary_condition.mask_width_percent = 0.25
    cfg.boundary_condition.strength = 2.0
    controller = SimulationController(cfg)
    strategy = controller.boundary_condition.absorption
    strategy.set_time_step(0.1)
    np.testing.assert_allclose(strategy.density_loss_rate(), strategy.strength * strategy.profile)
    np.testing.assert_allclose(
        strategy.apply_absorption(np.ones(controller.grid.shape, dtype=complex)),
        np.exp(-0.5 * strategy.strength * 0.1 * strategy.profile),
    )
    assert strategy.profile[controller.grid.ny // 2, controller.grid.nx // 2] == 0.0


def test_slow_single_reduced_decay_retains_more_reservoir(example_plugins):
    reference = _comparison_config()
    reference.solver.total_time = 0.05
    reference.laser.P0 = 0.5
    candidate = deepcopy(reference)
    candidate.reservoir.reservoir_type = "example-slow-single"
    candidate.reservoir.extra = {"decay_factor": 0.5}
    builtin = SimulationController(reference)
    builtin.run()
    plugin = SimulationController(candidate)
    plugin.run()
    assert plugin.reservoir.get_reservoir_density().mean() > builtin.reservoir.get_reservoir_density().mean()


def test_first_plugin_multiple_laser_cli(example_plugins, tmp_path, monkeypatch):
    import polarism as ps
    from polarism.cli import main

    laser_file = tmp_path / "lasers.yaml"
    laser_file.write_text(
        "lasers:\n"
        "  - laser_type: example-ring\n"
        "    ring_radius: 8.0\n"
        "    P0: 0.02\n"
        "    sigma_space: 2.0\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "polarism", "--laser.mode", "multiple", "--laser.config-file", str(laser_file),
        "--grid.nx", "32", "--grid.ny", "32", "--grid.lx", "40", "--grid.ly", "40",
        "--reservoir.reservoir-type", "single", "--solver.method", "rk4-fdm",
        "--solver.dt", "0.001", "--solver.total-time", "0.01",
        "--result.save-results", "--result.formats", "hdf5",
        "--result.output-directory", str(tmp_path / "results"),
    ])
    main()
    runs = list((tmp_path / "results").iterdir())
    assert len(runs) == 1
    with ps.load_results(runs[0]) as saved:
        pump = saved.fields["pump"][0]
        assert pump.shape == (32, 32)
        assert pump.max() > 0.0
