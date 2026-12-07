"""Focused regression coverage for sweep, CLI, and plugin review fixes."""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from polarism import Config, Sweep, load_results
from polarism.cli import main
from polarism.laser.laser_registry import available_lasers
from polarism.plugins import load_plugins
from polarism.sweep import _config_signature, _json_value, _write_manifest, autotune_batch_size
from polarism.sweep_config import override_kind


def tiny_config(tmp_path):
    cfg = Config()
    cfg.grid.nx = 8
    cfg.grid.ny = 8
    cfg.solver.dt = 0.001
    cfg.solver.total_time = 0.002
    cfg.noise.seed = 7
    cfg.result.output_directory = str(tmp_path / "runs")
    return cfg


@pytest.mark.parametrize("path", ["result.save_results", "checkpoint.every", "stop.steady_state"])
def test_run_level_overrides_require_base_config(tmp_path, path):
    with pytest.raises(ValueError, match="base config"):
        Sweep(tiny_config(tmp_path), {path: [True]})


@pytest.mark.parametrize("path", ["lasers.delay", "grid.unknown", "solver.unknown",
                                   "terms.name", "sweep.unknown"])
def test_invalid_override_paths_raise_value_error(path):
    with pytest.raises(ValueError, match="Unknown sweep path"):
        override_kind(path)


@pytest.mark.parametrize("value", ["continuous-gaussian", 0.2])
def test_string_and_scalar_parameter_values_are_rejected(tmp_path, value):
    with pytest.raises(ValueError, match="nonempty sequence"):
        Sweep(tiny_config(tmp_path), {"laser.P0": value})


def test_empty_zip_and_unstarted_directory(tmp_path):
    cfg = tiny_config(tmp_path)
    with pytest.raises(ValueError, match="at least one path"):
        Sweep(cfg, {}, mode="zip")
    assert Sweep(cfg, {"laser.P0": [0.2]}).run_directory is None


def test_resume_rejects_noise_and_explicit_seed_before_controller(tmp_path, monkeypatch):
    cfg = tiny_config(tmp_path)
    cfg.result.save_results = True
    cfg.result.save_hdf5 = True
    sweep = Sweep(cfg, {"laser.P0": [0.2]})
    with sweep.run() as result:
        run_directory = result.path

    import polarism.sweep as sweep_module

    def forbidden_controller(*args, **kwargs):
        raise AssertionError("controller constructed before resume validation")

    monkeypatch.setattr(sweep_module, "SimulationController", forbidden_controller)
    for changed in ("stochastic_strength", "seed"):
        updated = tiny_config(tmp_path)
        updated.result.save_results = True
        updated.result.save_hdf5 = True
        setattr(updated.noise, changed, 2.0 if changed == "stochastic_strength" else 99)
        with pytest.raises(ValueError, match="simulation config differs"):
            Sweep(updated, {"laser.P0": [0.2]}).run(resume=run_directory)


def test_noise_signature_and_json_arrays(tmp_path):
    first = tiny_config(tmp_path)
    second = tiny_config(tmp_path)
    second.noise.stochastic = "wigner"
    assert _config_signature(first) != _config_signature(second)
    assert _json_value(np.array([3])) == 3
    with pytest.raises(TypeError, match="cannot be encoded"):
        _json_value(np.array([1, 2]))


def test_atomic_manifest_and_zero_batch_limit(tmp_path):
    path = tmp_path / "sweep.json"
    _write_manifest(path, {"parameters": [{"laser.P0": np.float64(0.2)}]})
    assert json.loads(path.read_text())["parameters"][0]["laser.P0"] == 0.2
    assert list(tmp_path.iterdir()) == [path]
    with pytest.raises(ValueError, match="at least 1"):
        autotune_batch_size(0, lambda size, steps: 1.0)


def test_rejected_plugin_rolls_back_and_can_be_corrected(tmp_path, monkeypatch):
    package = tmp_path / "polarism_plugins"
    package.mkdir()
    plugin = package / "bad_api.py"
    source = ('from polarism.laser import register_laser\n'
              '@register_laser("review-plugin-laser")\n'
              'class ReviewLaser:\n    pass\n')
    plugin.write_text('POLARISM_PLUGIN_API = 1\n' + source)
    monkeypatch.setattr(sys, "path", list(sys.path))
    before = {name: module for name, module in sys.modules.items()
              if name == "polarism_plugins" or name.startswith("polarism_plugins.")}
    for name in before:
        del sys.modules[name]
    try:
        with pytest.raises(RuntimeError, match="POLARISM_PLUGIN_API"):
            load_plugins(tmp_path)
        assert "review-plugin-laser" not in available_lasers
        assert "polarism_plugins.bad_api" not in sys.modules
        plugin.write_text('POLARISM_PLUGIN_API = 2\n' + source + '\n')
        assert load_plugins(tmp_path) == ["polarism_plugins.bad_api"]
        assert "review-plugin-laser" in available_lasers
    finally:
        available_lasers.pop("review-plugin-laser", None)
        for name in list(sys.modules):
            if name == "polarism_plugins" or name.startswith("polarism_plugins."):
                del sys.modules[name]
        sys.modules.update(before)


def test_regular_plugin_packages_from_two_roots_are_rejected(tmp_path, monkeypatch):
    roots = [tmp_path / "first", tmp_path / "second"]
    for root, leaf in zip(roots, ("a", "b")):
        package = root / "polarism_plugins"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
        (package / f"{leaf}.py").write_text("VALUE = 1\n")
    monkeypatch.setattr(sys, "path", list(sys.path))
    before = {name: module for name, module in sys.modules.items()
              if name == "polarism_plugins" or name.startswith("polarism_plugins.")}
    for name in before:
        del sys.modules[name]
    try:
        load_plugins(roots[0])
        with pytest.raises(RuntimeError, match="already loaded from"):
            load_plugins(roots[1])
    finally:
        for name in list(sys.modules):
            if name == "polarism_plugins" or name.startswith("polarism_plugins."):
                del sys.modules[name]
        sys.modules.update(before)


@pytest.mark.parametrize("equals_form", [False, True])
def test_real_cli_config_and_sweep_writes_manifest(tmp_path, monkeypatch, equals_form):
    cfg = tiny_config(tmp_path)
    cfg.result.save_results = True
    cfg.result.save_hdf5 = True
    config_path = cfg.to_yaml(tmp_path / "base.yaml")
    sweep_path = tmp_path / "sweep.yaml"
    sweep_path.write_text("parameters:\n  laser.P0: [0.2, 0.3]\nsweep:\n  batch_size: 1\n")
    monkeypatch.chdir(tmp_path)
    args = ["polarism", "--config", str(config_path)]
    args.extend([f"--sweep={sweep_path}"] if equals_form else ["--sweep", str(sweep_path)])
    monkeypatch.setattr(sys, "argv", args)
    main()
    manifests = list((tmp_path / "runs").glob("*/sweep.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text())
    assert manifest["parameters"] == [{"laser.P0": 0.2}, {"laser.P0": 0.3}]
    assert manifest["batch_sizes"] == [1, 1]
    assert (manifests[0].parent / "batch_000" / "complete").exists()
    with load_results(manifests[0].parent) as results:
        assert [results.member(index).config["laser"]["P0"] for index in range(2)] == [0.2, 0.3]


def test_cli_help_lists_file_switches(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["polarism", "--help"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 0
    output = capsys.readouterr().out
    assert "--config PATH" in output
    assert "--sweep PATH" in output
