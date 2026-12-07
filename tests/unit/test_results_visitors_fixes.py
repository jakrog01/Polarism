"""Regression coverage for result visitor cadence and animation rendering."""
from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from polarism.config.validation import ConfigValidationError, validate_config
from polarism.results.real_time_visualization import RealTimeVisualization
from polarism.results.result_groups import ResultScalar, ResultScalarGroup
from polarism.results.result_node import ResultNode
from polarism.results.results_manager import ResultsManager
from polarism.results.visitors.animation_visitor import AnimationFieldSpec, AnimationVisitor
from polarism.results.visitors.result_visitor import ResultVisitor
from polarism.results.rendering.video_encoder import FFmpegRawVideoEncoder, probe_nvenc_with_fallback
from polarism.simulation_controller import SimulationController
from tests.unit.conftest import small_config


@pytest.mark.parametrize("name, expected", [
    ("run.v1/movie", "run.v1/movie.mkv"),
    ("./res/movie", "res/movie.mkv"),
    ("movie.mp4", "movie.mkv"),
])
def test_animation_output_path_rewrite(tmp_path, monkeypatch, name, expected):
    class Encoder:
        def open(self, width, height, fps, path):
            self.path = path

    encoder = Encoder()
    monkeypatch.setattr("polarism.results.visitors.animation_visitor.create_encoder",
                        lambda backend, name: (encoder, "ffv1"))
    visitor = AnimationVisitor(str(tmp_path / name), [AnimationFieldSpec("density", "magma")])
    visitor._vmins, visitor._vmaxs = [0.0], [1.0]
    visitor._open_encoder([np.zeros((2, 2))])
    assert encoder.path == str(tmp_path / expected)


def test_nvenc_probe_falls_back_to_cpu(monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        name = command[command.index("-c:v") + 1]
        return SimpleNamespace(returncode=1 if name == "h264_nvenc" else 0)

    monkeypatch.setattr("polarism.results.rendering.video_encoder._available_encoders",
                        lambda path: {"h264_nvenc", "libx264rgb"})
    monkeypatch.setattr("polarism.results.rendering.video_encoder.subprocess.run", run)
    original = FFmpegRawVideoEncoder("h264_nvenc", "ffmpeg")
    with pytest.warns(RuntimeWarning, match="falling back"):
        selected, name = probe_nvenc_with_fallback(original, "h264_nvenc", 128, 64, 8)
    assert name == "libx264rgb" and selected._encoder_name == name
    assert all("-frames:v" in command and "128x64" in command for command in calls)


def test_animation_finalize_failure_sets_status(tmp_path):
    visitor = AnimationVisitor(str(tmp_path / "movie.mp4"), [AnimationFieldSpec("density", "magma")])
    visitor._encoder = Mock()
    visitor._encoder.close.side_effect = RuntimeError("close failed")
    with pytest.raises(RuntimeError, match="close failed"):
        visitor.finalize()
    assert visitor.status == "failed" and visitor.error_message == "close failed"


def test_manager_selects_only_due_visitors():
    count = Mock(return_value=np.ones((2, 2)))
    manager = ResultsManager()
    manager.nodes = [ResultNode("density", count, lambda x: x.sum(), "magma", None, True, True)]

    class Visitor(ResultVisitor):
        def __init__(self):
            self.times = []

        def needs(self, nodes):
            return {"density"}

        def visit_all(self, nodes, **context):
            self.times.append(context["t"])

    storage, view = Visitor(), Visitor()
    manager.add_visitor(storage)
    manager.add_visitor(view)
    manager.step(0.0, visitors=[storage, view])
    manager.step(0.03, visitors=[view])
    manager.step(0.05, visitors=[storage])
    assert storage.times == [0.0, 0.05]
    assert view.times == [0.0, 0.03]
    assert count.call_count == 3


def test_live_view_does_not_change_saved_times(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "pause", lambda seconds: None)
    times = []
    for live in (False, True):
        cfg = small_config(result__save_results=True, result__save_hdf5=True,
                           result__output_directory=str(tmp_path / str(live)))
        cfg.solver.dt = 0.001
        cfg.solver.total_time = 0.004
        cfg.result.save_every = 0.002
        cfg.result.real_time_view = live
        cfg.result.real_time_refresh_interval = 0.001
        controller = SimulationController(cfg)
        controller.run()
        from polarism.results import load_results
        with load_results(controller.run_directory) as result:
            times.append(result.time.copy())
        if live:
            plt.close("all")
    np.testing.assert_array_equal(times[0], times[1])
    np.testing.assert_allclose(times[1], [0.0, 0.002, 0.004])


def test_save_only_tick_skips_live_only_node(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "pause", lambda seconds: None)
    cfg = small_config(result__save_results=True, result__save_hdf5=True,
                       result__output_directory=str(tmp_path), result__real_time_view=True)
    cfg.solver.dt = 0.001
    cfg.solver.total_time = 0.004
    cfg.result.save_every = 0.002
    cfg.result.real_time_refresh_interval = 0.003
    controller = SimulationController(cfg)
    computed_at = []

    def compute_view_only(**context):
        computed_at.append(context["state"].t)
        return np.asarray(1.0)

    controller.results_manager.nodes.append(ResultNode(
        "view_only", compute_view_only, lambda value: value,
        None, None, True, False, is_field=False,
    ))
    controller.run()
    np.testing.assert_allclose(computed_at, [0.0, 0.003])
    plt.close("all")


def test_partial_live_scalar_and_group_updates(monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "pause", lambda seconds: None)
    view = RealTimeVisualization([], [ResultScalar("N"), ResultScalar("M")],
                                 [ResultScalarGroup("G", ["a", "b"])], 3.0, [0, 1, 0, 1])
    view.update(0.0, scalars={"N": 1.0, "M": 2.0}, scalar_groups={"G": {"a": 1.0, "b": 2.0}})
    view.update(1.0, scalars={"M": 3.0}, scalar_groups={"G": {"b": 3.0}})
    view.update(2.0, scalars={"N": 4.0}, scalar_groups={"G": {"a": 4.0}})
    assert list(view._lines["N"].get_xdata()) == [0.0, 2.0]
    assert list(view._lines["M"].get_xdata()) == [0.0, 1.0]
    assert list(view._group_lines["G"]["a"].get_xdata()) == [0.0, 2.0]
    assert list(view._group_lines["G"]["b"].get_xdata()) == [0.0, 1.0]
    plt.close("all")


def test_nan_auto_color_limits_fall_back_to_unit_interval():
    visitor = AnimationVisitor("unused.mp4", [AnimationFieldSpec("density", "magma")])
    visitor._sample_buf = [[np.array([[np.nan, np.inf], [-np.inf, np.nan]], dtype=np.float32)]]
    assert visitor._stats_from_buffer() == ([0.0], [1.0])


def test_animation_samples_are_host_float32_copies():
    visitor = AnimationVisitor("unused.mp4", [AnimationFieldSpec("density", "magma")], sample_frames=2)
    source = np.ones((2, 2), dtype=np.float64)
    visitor._encode_frame([source], t=0.0)
    source[:] = 9.0
    assert visitor._sample_buf[0][0].dtype == np.float32
    np.testing.assert_array_equal(visitor._sample_buf[0][0], np.ones((2, 2)))


def test_unknown_animation_source_rejected_at_registration():
    manager = ResultsManager()
    manager.nodes = [ResultNode("density", lambda: None, lambda x: x, "magma", None, True, True)]
    visitor = AnimationVisitor("unused.mp4", [AnimationFieldSpec("unknown", "magma")])
    with pytest.raises(ValueError, match="Unknown animation panel source.*unknown"):
        manager.add_visitor(visitor)


@pytest.mark.parametrize("field, value", [
    ("animation_fps", 0),
    ("animation_fps", 1.5),
    ("animation_backend", "pynvvideocodec"),
    ("animation_encoder", ""),
    ("animation_encoder", "not-an-encoder"),
])
def test_animation_config_validation(field, value):
    cfg = small_config()
    setattr(cfg.result, field, value)
    with pytest.raises(ConfigValidationError, match=field):
        validate_config(cfg)


def test_live_view_draw_error_disables_without_closing(monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "pause", lambda seconds: None)
    view = RealTimeVisualization([], [], [], 1.0, [0, 1, 0, 1])
    monkeypatch.setattr(plt, "draw", Mock(side_effect=RuntimeError("display failed")))
    with pytest.warns(RuntimeWarning, match="Live view disabled"):
        view.update(0.0)
    assert view._disabled and not view._closed
    view.update(1.0)
    plt.close("all")


def test_live_view_failure_does_not_stop_simulation(monkeypatch):
    cfg = small_config(result__real_time_view=True)
    cfg.solver.dt = 0.001
    cfg.solver.total_time = 0.003
    cfg.result.real_time_refresh_interval = 0.001
    controller = SimulationController(cfg)
    monkeypatch.setattr(controller.visualizer, "update", Mock(side_effect=RuntimeError("display failed")))
    with pytest.warns(UserWarning, match="optional visitor"):
        controller.run()
    assert controller.state.t == pytest.approx(cfg.solver.total_time)
    assert controller.visualizer._disabled and not controller.visualizer._closed


def test_import_polarism_does_not_import_pyplot():
    result = subprocess.run(
        [sys.executable, "-c", "import polarism, sys; assert 'matplotlib.pyplot' not in sys.modules"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
