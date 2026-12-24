"""Fourier projection of the Lawson field and Wigner increments."""
from dataclasses import replace

import numpy as np
import pytest

from polarism.compute_engine import compute_engine, has_cuda_device
from polarism.config.simulation_parameters import Config
from polarism.config.validation import ConfigValidationError, validate_config
from polarism.model_terms import Term, available_terms
from polarism.results.visitors.result_visitor import ResultVisitor
from polarism.simulation_controller import SimulationController
from polarism.sweep import Sweep
from tests.unit.conftest import small_config


def _config(**overrides):
    settings = dict(
        solver__method="ifrk-fft-cuda", solver__tableau="dp5",
        solver__k_max_um=0.95, boundary_condition__absorption="cap",
        noise__stochastic="wigner", compute_engine__use_gpu=False,
        laser__P0=2.0,
    )
    return small_config(**(settings | overrides))


def _mask(run):
    return compute_engine.to_cpu(run.grid.k_squared) ** 0.5 <= run.cfg.solver.k_max_um


def _assert_projected(run, field):
    axes = tuple(range(-run.grid.ndim, 0))
    spectrum = np.fft.fftn(compute_engine.to_cpu(field), axes=axes)
    if run.cfg.solver.precision == "single":
        tolerance = 2e-7
    else:
        tolerance = 2e-15
    assert np.linalg.norm(spectrum[..., ~_mask(run)]) <= tolerance * np.linalg.norm(spectrum)


def _output(run):
    return tuple(compute_engine.to_cpu(array).copy()
                 for array in (run.state.field, *run.reservoir.get_state()))


@pytest.mark.parametrize("cutoff", [None, 0.95])
def test_config_round_trip(tmp_path, cutoff):
    cfg = _config()
    if cutoff is None:
        assert Config().solver.k_max_um is None
        cfg.solver = replace(Config().solver, method="ifrk-fft-cuda", dt=cfg.solver.dt)
    else:
        cfg.solver.k_max_um = cutoff
    path = cfg.to_yaml(tmp_path / "input.yaml")
    restored = Config.from_yaml(path)
    assert restored.solver.k_max_um == cutoff
    before, after = SimulationController(cfg), SimulationController(restored)
    before.run()
    after.run()
    for actual, expected in zip(_output(after), _output(before)):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("ndim", [1, 2])
@pytest.mark.parametrize("stochastic", ["none", "wigner"])
def test_initial_stages_noise_and_visitors(ndim, stochastic, monkeypatch):
    class CheckedRate(Term):
        category = "rate"

        def coefficient(self, field, reservoir, reservoir_fields, t):
            _assert_projected(run, field)
            return 0.02 * np.abs(field)

    monkeypatch.setitem(available_terms, "projection-test-rate", CheckedRate)
    cfg = _config(grid__ndim=ndim, noise__stochastic=stochastic,
                  physics__kinetic_relaxation_eta=0.08, drive__enabled=True,
                  drive__amplitude=0.2, drive__kx=5 * 2 * np.pi / 20,
                  terms={"projection-test-rate": {}})
    run = SimulationController(cfg, members=[{}, {"noise.seed": 17, "laser.P0": 3.0}])
    _assert_projected(run, run.state.field)
    raw = 0.2 + 0.3 * np.exp(5j * 2 * np.pi * run.grid.X / cfg.grid.lx)
    run.set_initial_state(np.stack((raw, 2 * raw))[:, None])
    np.testing.assert_allclose(run.state.psi[0], 0.2, atol=1e-15)
    original = run.reservoir.get_derivatives

    def checked_derivatives(field, *args, **kwargs):
        _assert_projected(run, field)
        return original(field, *args, **kwargs)

    monkeypatch.setattr(run.reservoir, "get_derivatives", checked_derivatives)
    times = []

    class Fields(ResultVisitor):
        def needs(self, nodes):
            return set()

        def visit_all(self, nodes, *, state, t, **context):
            _assert_projected(run, state.field)
            assert not np.any(state.field_k[..., ~_mask(run)])
            times.append(t)

    run.add_visitor(Fields())
    run.run()
    assert times == [i * cfg.solver.dt for i in range(11)]
    assert np.all(run.reservoir.get_state()[0] > 0)


@pytest.mark.parametrize("method", ["ifrk-fft-cuda", "ifrk4-fft-cuda"])
def test_plane_wave_inside_cutoff(method):
    cfg = _config(solver__method=method, grid__ndim=1, laser__P0=0,
                  reservoir__reservoir_type="none", noise__enabled=False,
                  boundary_condition__absorption="no-absorption",
                  initial_condition__type="plane-wave", initial_condition__kx=2 * np.pi / 20)
    projected = SimulationController(cfg)
    full = SimulationController(replace(cfg, solver=replace(cfg.solver, k_max_um=None)))
    projected.run()
    full.run()
    np.testing.assert_allclose(projected.state.field, full.state.field, rtol=1e-14)


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda_device(), reason="CUDA unavailable")
@pytest.mark.parametrize("stochastic", ["none", "wigner"])
@pytest.mark.parametrize("ndim,precision", [(1, "double"), (2, "single")])
def test_gpu_paths_match_cpu(stochastic, ndim, precision, monkeypatch):
    # different pumps, so that advance() takes the CUDA graph path
    members = [{}, {"noise.seed": 15, "physics.gamma_C": 0.2, "laser.P0": 1.5}]
    cfg = _config(grid__ndim=ndim, noise__stochastic=stochastic, solver__precision=precision)
    cpu = SimulationController(cfg, members=members)
    cpu.solver.advance(cpu.model, cpu.state, 6)
    expected = _output(cpu)
    cfg.compute_engine.use_gpu = True
    for mode in ("generic", "fused", "graph"):
        run = SimulationController(cfg, members=members)
        if mode == "generic":
            monkeypatch.setattr(run.solver, "_cuda", lambda reservoir: None)
        if mode == "fused":
            for step in range(6):
                run.solver.step(run.model, run.state)
                if run.model.noise is not None:
                    run.model.noise.apply_to_state(run.state, run.reservoir, step)
                _assert_projected(run, run.state.field)
        else:
            run.solver.advance(run.model, run.state, 6)
        if mode == "graph":
            assert run.solver._fused._graph_cache
            assert not run.solver._fused._graphs_failed
        _assert_projected(run, run.state.field)
        assert not np.any(compute_engine.to_cpu(run.state.field_k)[..., ~_mask(run)])
        tolerance = 2e-7 if precision == "single" else 2e-14
        for actual, wanted in zip(_output(run), expected):
            np.testing.assert_allclose(actual, wanted, rtol=0, atol=tolerance)


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda_device(), reason="CUDA unavailable")
@pytest.mark.parametrize("ndim", [1, 2])
def test_fused_kinetic_noise_matches_cpu(ndim):
    cfg = _config(grid__ndim=ndim, physics__kinetic_relaxation_eta=0.08,
                  initial_condition__type="plane-wave", initial_condition__kx=2 * np.pi / 20)
    cpu = SimulationController(cfg)
    cpu.solver.advance(cpu.model, cpu.state, 4)
    expected = _output(cpu)
    cfg.compute_engine.use_gpu = True
    gpu = SimulationController(cfg)
    gpu.solver.advance(gpu.model, gpu.state, 4)
    assert gpu.solver._fused is not None
    _assert_projected(gpu, gpu.state.field)
    for actual, wanted in zip(_output(gpu), expected):
        np.testing.assert_allclose(actual, wanted, rtol=0, atol=2e-14)


def test_stationary_vacuum_at_two_grid_spacings():
    measured = []
    for nx in (16, 32):
        cfg = _config(grid__ndim=1, grid__nx=nx, noise__initial="none",
                      solver__tableau="rk4", solver__dt=0.04, laser__P0=0.0,
                      boundary_condition__absorption="no-absorption",
                      reservoir__reservoir_type="none", physics__gamma_C=1.0,
                      physics__R=0.0, physics__g_C=0.0)
        run = SimulationController(cfg, members=[{"noise.seed": i} for i in range(32)])
        assert not np.any(run.state.field)
        run.solver.advance(run.model, run.state, 150)
        samples = []
        for _ in range(20):
            run.solver.advance(run.model, run.state, 5)
            samples.append(np.mean(np.abs(run.state.field) ** 2))
        expected = 7 / (2 * cfg.grid.lx)
        assert _mask(run).sum() == 7
        measured.append(np.mean(samples))
        assert measured[-1] == pytest.approx(expected, rel=0.1)
    assert measured[0] == pytest.approx(measured[1], rel=0.1)


def test_vacuum_correction_uses_kept_modes():
    cfg = _config(noise__initial="none", noise__stochastic_strength=0.8,
                  result__accumulators={"g2": {}, "momentum-distribution": {}})
    run = SimulationController(cfg)
    for accumulator in run._accumulators.values():
        accumulator.update(run.state, 0.0)
    mask = _mask(run)
    volume = cfg.grid.lx * cfg.grid.ly
    vacuum_density = cfg.noise.stochastic_strength * mask.sum() / (2 * volume)
    density, squared, _ = run._accumulators["g2"].results()
    np.testing.assert_allclose(density.value, -vacuum_density)
    np.testing.assert_allclose(squared.value, 2 * vacuum_density ** 2)
    momentum, _ = run._accumulators["momentum-distribution"].results()
    np.testing.assert_allclose(momentum.value, -0.4 * np.fft.fftshift(mask))


def test_pumped_run_agrees_on_two_grid_spacings():
    spectra = []
    for nx in (32, 64):
        cfg = _config(grid__ndim=1, grid__nx=nx, noise__enabled=False,
                      solver__total_time=1.0, boundary_condition__absorption="no-absorption")
        cfg.laser.profile = {"type": "gaussian", "sigma": 2.0}
        run = SimulationController(cfg)
        x = run.grid.X
        run.set_initial_state((0.2 + 0.05 * np.cos(2 * np.pi * x / cfg.grid.lx)).astype(complex))
        run.run()
        mask = _mask(run)
        spectra.append(run.state.psi_k[mask] / nx * np.exp(-1j * run.grid.kx[mask] * x[0]))
    np.testing.assert_allclose(spectra[0], spectra[1], rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("cutoff", [0.0, -1.0, np.inf, -np.inf, np.nan])
def test_cutoff_must_be_positive_and_finite(cutoff):
    with pytest.raises(ConfigValidationError, match="solver.k_max_um"):
        validate_config(_config(solver__k_max_um=cutoff))


@pytest.mark.parametrize("overrides,error", [
    ({"solver__method": "ip-rk4"}, "does not support solver.k_max_um"),
    ({"physics__spin": "spinor"}, "requires a scalar field"),
    ({"solver__adaptive": True}, "requires fixed steps"),
    ({"boundary_condition__absorption": "mask"}, "no after-step action"),
    ({"grid__grid_type": "closed-interval"}, "requires a periodic grid"),
    ({"grid__ly": 60.0}, "smallest Nyquist wavenumber"),
])
def test_unsupported_configs(overrides, error):
    with pytest.raises(ConfigValidationError, match=error):
        validate_config(_config(**overrides))


def test_sweep_cutoffs_are_grouped():
    cfg = _config()
    path = "solver.k_max_um"
    with pytest.raises(ValueError, match="solver.k_max_um is non-batchable"):
        SimulationController(cfg, members=[{}, {path: 1.5}])
    sweep = Sweep(cfg, {path: [0.95, 1.5]})
    assert [group["indices"] for group in sweep.groups] == [[0], [1]]


@pytest.mark.parametrize("with_spectrum", [False, True])
def test_checkpoint_resume(tmp_path, with_spectrum):
    cfg = _config(physics__kinetic_relaxation_eta=0.08)
    full = SimulationController(cfg)
    full.solver.advance(full.model, full.state, 10)
    first = SimulationController(cfg)
    first.solver.advance(first.model, first.state, 4)
    if not with_spectrum:
        first.state.psi = first.state.psi + 0.1 * np.exp(5j * 2 * np.pi * first.grid.X / cfg.grid.lx)
    path = tmp_path / "checkpoint.h5"
    first.save_checkpoint(path)
    resumed = SimulationController(cfg)
    resumed.load_checkpoint(path)
    _assert_projected(resumed, resumed.state.field)
    resumed.solver.advance(resumed.model, resumed.state, 6)
    for actual, expected in zip(_output(resumed), _output(full)):
        if with_spectrum:
            np.testing.assert_array_equal(actual, expected)
        else:
            np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-15)
