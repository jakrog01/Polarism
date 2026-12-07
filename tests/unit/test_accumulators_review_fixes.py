"""Regression coverage for member spectra and correlation estimators."""
from __future__ import annotations

import numpy as np
import pytest

from polarism.analysis import g1, g2
from polarism.config.validation import ConfigValidationError, validate_config
from polarism.results.reader import Results, SweepResults
from polarism.simulation_controller import SimulationController
from tests.unit.conftest import small_config


def spectrum_config(axis):
    cfg = small_config(noise__enabled=False, reservoir__reservoir_type="none",
                       laser__P0=0.0, solver__total_time=0.15)
    cfg.result.accumulators = {f"spectrum-{axis}": {"every": 0.01, "segment": 8}}
    cfg.checkpoint.on_signal = False
    return cfg


def sweep_from_accumulated(results):
    values = {result.name: np.asarray(result.value) for result in results}
    metadata = {result.name: {"dims": result.dims, "linear": result.linear, "samples": 8}
                for result in results}
    batch = Results(np.array([]), {}, {}, {}, {}, {}, None, None, {},
                    accumulated=values, accumulated_meta=metadata)
    sweep = SweepResults.__new__(SweepResults)
    sweep._results = [batch]
    sweep._locations = [(0, 0), (0, 1)]
    sweep.parameters = [{}, {}]
    return sweep


@pytest.mark.parametrize("axis", ["k", "x"])
def test_batched_hbar_sets_each_energy_axis_and_density(axis):
    cfg = spectrum_config(axis)
    hbars = np.array([0.5, 1.0])
    controller = SimulationController(cfg, members=[{"physics.hbar": float(hbar)}
                                                    for hbar in hbars])
    accumulator = controller._accumulators[f"spectrum-{axis}"]
    amplitude = 0.7
    spatial = np.full(controller.grid.shape, amplitude, dtype=complex)
    for index in range(8):
        phase = np.exp(-2j * np.pi * index / 8)
        controller.state.psi = np.stack([spatial * phase, spatial * phase])
        accumulator.update(controller.state, index * 0.01)
    spectrum, coordinates = accumulator.results()
    values = np.asarray(spectrum.value)
    energies = np.asarray(coordinates.value)
    widths = 2 * np.pi * hbars / (8 * 0.01)
    spacing = np.diff(energies, axis=-1)
    np.testing.assert_allclose(spacing, np.broadcast_to(widths[:, None], spacing.shape))
    peaks = np.argmax(values.sum(axis=-1), axis=-1)
    np.testing.assert_allclose(energies[np.arange(2), peaks], widths)
    expected = amplitude ** 2 * (controller.grid.lx * controller.grid.ly if axis == "k" else controller.grid.nx)
    np.testing.assert_allclose(values.sum(axis=(-2, -1)) * widths, expected, rtol=1e-12)


@pytest.mark.parametrize("axis", ["k", "x"])
@pytest.mark.parametrize("physics", ["drive", "hbar", "same"])
def test_sweep_spectrum_mean_requires_matching_energy_axes(axis, physics):
    cfg = spectrum_config(axis)
    if physics == "drive":
        cfg.drive.enabled = True
        members = [{"drive.energy": 0.5}, {"drive.energy": 1.5}]
    elif physics == "hbar":
        members = [{"physics.hbar": 0.5}, {"physics.hbar": 1.0}]
    else:
        members = [{"physics.hbar": 0.5}, {"physics.hbar": 0.5}]
    controller = SimulationController(cfg, members=members)
    accumulator = controller._accumulators[f"spectrum-{axis}"]
    for index in range(8):
        accumulator.update(controller.state, index * 0.01)
    sweep = sweep_from_accumulated(accumulator.results())
    name = f"spectrum_{axis}"
    if physics == "same":
        values = np.asarray(sweep._results[0].accumulated[name])
        np.testing.assert_allclose(sweep.mean(name), values.mean(axis=0))
    else:
        with pytest.raises(ValueError, match="different energy axes"):
            sweep.mean(name)
        np.testing.assert_array_equal(sweep.mean(name, members=[0]),
                                      sweep.member(0).accumulated[name])


def test_g1_requires_spatial_rank_and_preserves_spinor_lag_phase():
    n_k = np.zeros((2, 16))
    n_k[0, 16 // 2 + 3] = 4
    n_k[1, 16 // 2 - 2] = 7
    with pytest.raises(TypeError, match="ndim"):
        g1(n_k)
    coherence = g1(n_k, ndim=1)
    np.testing.assert_allclose(coherence[:, 8], [1, 1])
    np.testing.assert_allclose(coherence[:, 9],
                               np.exp(2j * np.pi * np.array([3, -2]) / 16))
    assert np.isnan(g1(np.zeros(16), ndim=1)).all()
    assert np.isnan(g1(-n_k, ndim=1)).all()
    with pytest.raises(ValueError, match="ndim"):
        g1(n_k, ndim=3)


def test_g2_nonpositive_mean_is_nan():
    values = g2(np.array([-1.0, 0.0, 2.0]), np.array([1.0, 1.0, 4.0]))
    assert np.isnan(values[:2]).all()
    assert values[2] == 1


def test_wigner_moments_for_two_member_strengths():
    cfg = spectrum_config("k")
    cfg.result.accumulators = {"g2": {}, "momentum-distribution": {}}
    cfg.noise.enabled = True
    cfg.noise.stochastic = "wigner"
    controller = SimulationController(cfg, members=[{"noise.stochastic_strength": 0.2},
                                                    {"noise.stochastic_strength": 0.4}])
    delta = np.array([0.2, 0.4]) / np.prod(controller.grid.spacing)
    physical_density = np.array([2.0, 3.0])
    raw_mean = physical_density + delta / 2
    spread = np.sqrt(delta * physical_density + delta ** 2 / 4)
    for index, sign in enumerate((-1, 1)):
        densities = raw_mean + sign * spread
        controller.state.psi = np.sqrt(densities)[:, None, None] * np.ones(controller.grid.shape)
        for accumulator in controller._accumulators.values():
            accumulator.update(controller.state, index * 0.01)
    g2_results = {result.name: np.asarray(result.value)
                  for result in controller._accumulators["g2"].results()}
    np.testing.assert_allclose(g2_results["density_mean"][:, 0, 0], physical_density)
    np.testing.assert_allclose(g2_results["density_squared_mean"][:, 0, 0], physical_density ** 2)
    np.testing.assert_allclose(g2_results["g2"], 1)
    coherence = {result.name: np.asarray(result.value)
                 for result in controller._accumulators["momentum-distribution"].results()}["g1"]
    np.testing.assert_allclose(coherence[:, controller.grid.ny // 2, controller.grid.nx // 2], 1)


def test_spectrum_x_rejects_y_outside_grid():
    cfg = spectrum_config("x")
    cfg.result.accumulators["spectrum-x"]["y"] = cfg.grid.ly / 2 + 0.01
    with pytest.raises(ConfigValidationError, match="grid extent"):
        validate_config(cfg)


@pytest.mark.parametrize("name", ["momentum-distribution", "g2"])
def test_empty_accumulator_warns_and_returns_no_results(name):
    cfg = spectrum_config("k")
    cfg.result.accumulators = {name: {}}
    controller = SimulationController(cfg)
    with pytest.warns(UserWarning, match="no samples"):
        assert controller._accumulators[name].results() == []


@pytest.mark.parametrize("ndim", [1, 2])
def test_saved_g1_uses_lag_dimensions(ndim):
    cfg = spectrum_config("k")
    cfg.grid.ndim = ndim
    cfg.result.accumulators = {"momentum-distribution": {}}
    controller = SimulationController(cfg)
    accumulator = controller._accumulators["momentum-distribution"]
    accumulator.update(controller.state, 0.0)
    results = {result.name: result for result in accumulator.results()}
    assert results["g1"].dims == (("lag_y", "lag_x") if ndim == 2 else ("lag_x",))
