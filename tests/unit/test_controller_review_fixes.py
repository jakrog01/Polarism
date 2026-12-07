"""Regression coverage for controller state and checkpoint contracts."""
from __future__ import annotations

from copy import deepcopy
import json

import h5py
import numpy as np
import pytest

from polarism.simulation_controller import SimulationController
from tests.unit.conftest import small_config


def config(tmp_path):
    cfg = small_config(noise__enabled=False, result__output_directory=str(tmp_path))
    cfg.solver.total_time = 0.02
    return cfg


def test_identical_member_physics_matches_separate_models(tmp_path):
    cfg = config(tmp_path)
    field = np.full(cfg.grid.nx * cfg.grid.ny, 0.2 + 0.1j).reshape(cfg.grid.ny, cfg.grid.nx)
    batch = SimulationController(cfg, members=[{"physics.g_C": 0.123}] * 2)
    batch.set_initial_state(field)
    batch.run()
    assert batch.model.physics.get("g_C") == 0.123
    single_cfg = deepcopy(cfg)
    single_cfg.physics.g_C = 0.123
    single = SimulationController(single_cfg)
    single.set_initial_state(field)
    single.run()
    np.testing.assert_allclose(batch.state.psi, np.stack([single.state.psi] * 2))
    for actual, expected in zip(batch.reservoir.get_state(), single.reservoir.get_state()):
        np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape))


def test_static_pump_uses_every_member(tmp_path):
    cfg = config(tmp_path)
    batch = SimulationController(cfg, members=[{"laser.delay": 0.0}, {"laser.delay": 0.01}])
    pump = next(node for node in batch._build_result_nodes() if node.name == "pump")
    assert not pump.static


def test_one_dimensional_batch_pump_has_public_shape(tmp_path):
    cfg = config(tmp_path)
    cfg.grid.ndim = 1
    cfg.result.save_results = True
    cfg.result.save_hdf5 = True
    batch = SimulationController(cfg, members=[{"laser.P0": 0.1}, {"laser.P0": 0.2}])
    batch.run()
    with h5py.File(batch.run_directory / "results.h5") as saved:
        assert saved["static/pump"].shape == (2, cfg.grid.nx)
        assert list(saved["static/pump"].attrs["dims"]) == ["member", "x"]


@pytest.mark.parametrize("path,value", [
    ("physics.hbar", 0.7),
    ("laser.P0", 0.8),
    ("potential.V1", -0.003),
    ("drive.amplitude", 0.1),
    ("boundary_condition.strength", 2.0),
    ("solver.method", "ip-rk4"),
    ("solver.dt", 0.005),
    ("solver.tableau", "dp5"),
    ("solver.precision", "single"),
    ("grid.lx", 30.0),
    ("grid.grid_type", "closed-interval"),
    ("reservoir.reservoir_type", "double"),
    ("noise.initial_amplitude", 0.2),
])
def test_checkpoint_rejects_changed_config_path(tmp_path, path, value):
    cfg = config(tmp_path)
    source = SimulationController(cfg)
    checkpoint = tmp_path / "checkpoint.h5"
    source.save_checkpoint(checkpoint)
    changed = deepcopy(cfg)
    section, name = path.split(".")
    setattr(getattr(changed, section), name, value)
    receiver = SimulationController(changed)
    with pytest.raises(ValueError, match="checkpoint configuration differs") as error:
        receiver.load_checkpoint(checkpoint)
    assert path in str(error.value)


def test_checkpoint_lists_all_differing_paths(tmp_path):
    cfg = config(tmp_path)
    checkpoint = tmp_path / "checkpoint.h5"
    SimulationController(cfg).save_checkpoint(checkpoint)
    changed = deepcopy(cfg)
    changed.physics.g_C = 0.2
    changed.grid.lx = 30
    with pytest.raises(ValueError) as error:
        SimulationController(changed).load_checkpoint(checkpoint)
    assert "physics.g_C" in str(error.value)
    assert "grid.lx" in str(error.value)


def test_checkpoint_rejects_changed_terms(tmp_path):
    cfg = config(tmp_path)
    checkpoint = tmp_path / "checkpoint.h5"
    SimulationController(cfg).save_checkpoint(checkpoint)
    receiver = SimulationController(cfg)
    receiver.cfg.terms = {"changed": {"strength": 1}}
    with pytest.raises(ValueError, match="terms.changed"):
        receiver.load_checkpoint(checkpoint)


def test_checkpoint_allows_continuation_settings(tmp_path):
    cfg = config(tmp_path)
    checkpoint = tmp_path / "checkpoint.h5"
    SimulationController(cfg).save_checkpoint(checkpoint)
    changed = deepcopy(cfg)
    changed.solver.total_time = 0.04
    changed.result.save_every = 0.01
    changed.checkpoint.every = 0.01
    changed.stop.rtol = 1e-4
    changed.compute_engine.gpu_device = 1
    SimulationController(changed).load_checkpoint(checkpoint)


def test_checkpoint_rejects_scalar_batch_and_member_changes(tmp_path):
    cfg = config(tmp_path)
    scalar = tmp_path / "scalar.h5"
    batched = tmp_path / "batched.h5"
    SimulationController(cfg).save_checkpoint(scalar)
    SimulationController(cfg, members=[{"laser.P0": 0.1}, {"laser.P0": 0.2}]).save_checkpoint(batched)
    with pytest.raises(ValueError, match="member"):
        SimulationController(cfg).load_checkpoint(batched)
    with pytest.raises(ValueError, match="member"):
        SimulationController(cfg, members=[{}, {}]).load_checkpoint(scalar)
    with pytest.raises(ValueError, match="member"):
        SimulationController(cfg, members=[{}, {}, {}]).load_checkpoint(batched)
    with pytest.raises(ValueError, match="overrides"):
        SimulationController(cfg, members=[{"laser.P0": 0.1}, {"laser.P0": 0.3}]).load_checkpoint(batched)


def test_set_initial_state_accepts_array_like_shapes(tmp_path):
    cfg = config(tmp_path)
    scalar = SimulationController(cfg)
    scalar.set_initial_state(np.ones((16, 16)).tolist())
    assert scalar.state.psi.shape == (16, 16)
    batch = SimulationController(cfg, members=[{}, {}])
    batch.set_initial_state(np.ones((2, 1, 16, 16)).tolist())
    assert batch.state.psi.shape == (2, 16, 16)
    batch.set_initial_state(np.ones((16, 16)).tolist())
    assert batch.state.psi.shape == (2, 16, 16)


@pytest.mark.parametrize("field", [
    np.zeros((2, 16, 16)),
    np.zeros((3, 1, 16, 16)),
    np.zeros((2, 2, 16, 16)),
    np.zeros((2, 1, 8, 16)),
])
def test_set_initial_state_rejects_bad_shape_without_mutation(tmp_path, field):
    batch = SimulationController(config(tmp_path), members=[{}, {}])
    before = batch.state.psi.copy()
    with pytest.raises(ValueError, match="psi shape"):
        batch.set_initial_state(field)
    np.testing.assert_array_equal(batch.state.psi, before)
    assert batch.state.t == 0


def test_scalar_controller_rejects_batch_and_bad_reservoir_without_mutation(tmp_path):
    scalar = SimulationController(config(tmp_path))
    before = scalar.state.psi.copy()
    with pytest.raises(ValueError, match="psi shape"):
        scalar.set_initial_state(np.ones((2, 1, 16, 16)))
    with pytest.raises(ValueError, match="reservoir batch or grid shape"):
        scalar.set_initial_state(np.ones((16, 16)), reservoir_state=[np.ones((8, 8))], t=1)
    np.testing.assert_array_equal(scalar.state.psi, before)
    assert scalar.state.t == 0


def test_set_initial_state_clears_resume_and_accumulators(tmp_path):
    cfg = config(tmp_path)
    cfg.result.accumulators = {"momentum-distribution": {"every": 0.01}}
    first = SimulationController(cfg)
    first.run()
    assert first._accumulators["momentum-distribution"].samples > 0
    first._resumed = True
    first.set_initial_state(np.ones((16, 16)))
    assert not first._resumed
    assert first._accumulators["momentum-distribution"].samples == 0
    assert first.accumulated == {}


def test_checkpoint_json_handles_numpy_scalar_overrides(tmp_path):
    cfg = config(tmp_path)
    batch = SimulationController(cfg, members=[{"laser.P0": np.float32(0.1)},
                                               {"laser.P0": np.float32(0.2)}])
    checkpoint = tmp_path / "checkpoint.h5"
    batch.save_checkpoint(checkpoint)
    with h5py.File(checkpoint) as saved:
        assert json.loads(saved.attrs["member_configs_json"])[0]["laser"]["P0"] == pytest.approx(0.1)
        assert json.loads(saved.attrs["config_signature_json"])["overrides"][1]["laser.P0"] == pytest.approx(0.2)
    SimulationController(cfg, members=[{"laser.P0": np.float32(0.1)},
                                       {"laser.P0": np.float32(0.2)}]).load_checkpoint(checkpoint)


def test_result_metadata_json_handles_numpy_scalar_override(tmp_path):
    cfg = config(tmp_path)
    cfg.result.save_results = True
    cfg.result.save_hdf5 = True
    cfg.result.save_npy = True
    cfg.result.save_json = True
    run = SimulationController(cfg, members=[{"laser.P0": np.float32(0.1)}])
    run.run()
    with h5py.File(run.run_directory / "results.h5") as saved:
        assert json.loads(saved["config"].attrs["json"])["laser"]["P0"] == pytest.approx(0.1)
    assert json.loads((run.run_directory / "metadata.json").read_text())["config"]["laser"]["P0"] == pytest.approx(0.1)


def test_resume_from_old_file_reports_version(tmp_path):
    checkpoint = tmp_path / "old.h5"
    with h5py.File(checkpoint, "w") as saved:
        saved.attrs["checkpoint_version"] = 1
    cfg = config(tmp_path)
    cfg.noise.seed = None
    cfg.checkpoint.resume_from = str(checkpoint)
    with pytest.raises(ValueError, match="checkpoint format v1.*supported: 2"):
        SimulationController(cfg)


@pytest.mark.parametrize("duration", [0.004, 0.015])
def test_total_time_requires_step_multiple(tmp_path, duration):
    cfg = config(tmp_path)
    cfg.solver.total_time = duration
    with pytest.raises(ValueError, match="solver.total_time must be an integer multiple"):
        SimulationController(cfg).run()


def test_animation_names_and_output_directory(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    controller = SimulationController(cfg)
    controller.cfg.result.animation_fields = ("|ψ|²",)
    with pytest.raises(ValueError, match="Unknown animation panel"):
        controller._init_animation()
    controller.cfg.result.animation_fields = ("density",)
    controller.cfg.result.animation_output = "movies/run.mp4"

    class Recorder:
        def __init__(self, **kwargs):
            self.output_path = kwargs["output_path"]

    monkeypatch.setattr("polarism.simulation_controller.AnimationVisitor", Recorder)
    monkeypatch.setattr(controller, "add_visitor", lambda visitor: None)
    controller._init_animation()
    assert controller.animation_visitor.output_path == controller.run_directory / "movies/run.mp4"


def test_animation_rejects_empty_panel_selection(tmp_path, monkeypatch):
    controller = SimulationController(config(tmp_path))
    monkeypatch.setattr(controller, "_build_result_nodes", lambda: [])
    with pytest.raises(ValueError, match="animation panel selection is empty"):
        controller._init_animation()


def test_animation_rejects_relative_path_outside_run_directory(tmp_path):
    controller = SimulationController(config(tmp_path))
    controller.cfg.result.animation_output = "../movie.mp4"
    with pytest.raises(ValueError, match="must stay inside the run directory"):
        controller._init_animation()


def test_animation_uses_explicit_output_directory(tmp_path, monkeypatch):
    run_directory = tmp_path / "run"
    controller = SimulationController(config(tmp_path), output_dir=run_directory)

    class Recorder:
        def __init__(self, **kwargs):
            self.output_path = kwargs["output_path"]

    monkeypatch.setattr("polarism.simulation_controller.AnimationVisitor", Recorder)
    monkeypatch.setattr(controller, "add_visitor", lambda visitor: None)
    controller._init_animation()
    assert controller.animation_visitor.output_path == run_directory / "animation.mp4"
