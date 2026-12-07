"""Pin the public examples and their documented small-run paths."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import polarism as ps
from polarism.compute_engine import compute_engine
from polarism.config.simulation_parameters import LaserParameters
from polarism.laser.laser_factory import LaserFactory


ROOT = Path(__file__).resolve().parents[2]


def test_lasers_setup_loads_five_pulses_with_listed_centers_and_widths(monkeypatch):
    monkeypatch.setattr(compute_engine, "xp", np)
    axis = np.linspace(-30.0, 30.0, 8)
    X, Y = np.meshgrid(axis, axis)
    lasers = LaserFactory.create_laser(
        LaserParameters(mode="multiple", config_file=str(ROOT / "examples" / "lasers_setup.yaml")),
        X, Y,
    )
    assert len(lasers) == 5
    assert [laser.laser_type for laser in lasers] == ["pulse-gaussian"] * 5
    assert [(laser.x0, laser.y0) for laser in lasers] == [
        (10, 0), (25, 0), (0, 20), (-25, 0), (0, -25),
    ]
    assert [laser.sigma_space for laser in lasers] == [15.0, 5.0, 5.0, 5.0, 5.0]
    assert [laser.P0 for laser in lasers] == [10.0, 1.0, 1.0, 1.0, 1.0]
    assert [laser.Pmax for laser in lasers] == [10.0, 1.0, 1.0, 1.0, 1.0]


def test_readme_basic_run_and_yaml_quickstarts_save_tiny_cpu_results(monkeypatch, tmp_path):
    from examples import basic_run

    original_controller = ps.SimulationController
    controllers = []

    def tiny_controller(cfg):
        cfg.grid.nx = cfg.grid.ny = 8
        cfg.solver.method = "rk4-fdm"
        cfg.solver.adaptive = False
        cfg.solver.dt = 0.001
        cfg.solver.total_time = 0.002
        cfg.result.save_every = 0.001
        cfg.result.output_directory = str(tmp_path / f"results_{len(controllers)}")
        cfg.compute_engine.use_gpu = False
        controller = original_controller(cfg)
        controllers.append(controller)
        return controller

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ps, "SimulationController", tiny_controller)
    readme = (ROOT / "README.md").read_text()
    snippet = readme.split("```python\n", 1)[1].split("\n```", 1)[0]
    exec(compile(snippet, str(ROOT / "README.md"), "exec"), {})
    basic_run.main()

    quickstart = (ROOT / "docs" / "getting-started" / "quickstart.md").read_text()
    yaml_source = quickstart.split("```yaml\n", 1)[1].split("\n```", 1)[0]
    yaml_path = tmp_path / "run.yaml"
    yaml_path.write_text(yaml_source)
    yaml_cfg = ps.Config.from_yaml(yaml_path)
    assert yaml_cfg.solver.method == "ifrk-fft-cuda"
    assert yaml_cfg.laser.laser_type == "continuous-gaussian"
    tiny_controller(yaml_cfg).run()

    assert len(controllers) == 3
    assert all(controller.cfg.laser.laser_type == "continuous-gaussian" for controller in controllers)
    for controller in controllers:
        with ps.load_results(controller.run_directory) as saved:
            assert saved.fields["density"].shape == (3, 8, 8)
            assert saved.scalars["norm"].shape == (3,)


def test_spectra_and_correlations_runs_on_tiny_cpu_grid(monkeypatch, tmp_path):
    from examples import spectra_and_correlations as example

    original_controller = ps.SimulationController
    original_configure = compute_engine.configure
    controllers = []

    def cpu_configure(config):
        config.use_gpu = False
        original_configure(config)

    def tiny_controller(cfg):
        cfg.grid.nx = cfg.grid.ny = 8
        cfg.solver.total_time = 0.8
        cfg.result.accumulators = {
            "spectrum-k": {"start": 0.0, "every": 0.1, "segment": 8},
            "momentum-distribution": {"start": 0.0, "every": 0.1},
        }
        controller = original_controller(cfg)
        controllers.append(controller)
        return controller

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(compute_engine, "configure", cpu_configure)
    monkeypatch.setattr(ps, "SimulationController", tiny_controller)
    try:
        example.main()
        assert len(controllers) == 1
        values = controllers[0].accumulated
        assert values["spectrum_k"].value.shape == (8, 8)
        assert values["spectrum_k_energy"].value.shape == (8,)
        assert values["momentum_distribution"].value.shape == (8, 8)
        assert values["g1"].value.shape == (8, 8)
        assert np.isfinite(values["spectrum_k"].value).all()
        assert np.isfinite(values["spectrum_k_energy"].value).all()
        assert np.isfinite(values["momentum_distribution"].value).all()
        assert np.isfinite(values["g1"].value).all()
        assert (tmp_path / "spectra_and_correlations.png").is_file()
    finally:
        example.plt.close("all")
