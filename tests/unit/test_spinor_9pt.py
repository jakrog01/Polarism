"""Nine-point spinor CUDA stencil checks."""
from copy import deepcopy

import numpy as np
import pytest

from polarism import SimulationController
from polarism.compute_engine import has_cuda_device
from polarism.config.validation import ConfigValidationError, validate_config
from polarism.solver.rk4_cuda_solver import (
    RK4CudaSolver, build_spinor_step_source, build_spinor_tiled_rhs_source,
    build_spinor_tiled_stage_source,
)
from tests.unit.test_spin_8c import _config, _initial, _run


def test_spinor_nine_point_rejected_on_cpu():
    cfg = _config("rk4-cuda", reservoir_components=1)
    cfg.solver.laplacian = "isotropic-9pt"
    with pytest.raises(ConfigValidationError, match="use_gpu"):
        validate_config(cfg)
    basic = deepcopy(cfg)
    basic.solver.laplacian = "five-point"
    run = SimulationController(basic)
    with pytest.raises(ValueError, match="requires CUDA"):
        RK4CudaSolver(cfg, run.grid, run.model)


@pytest.mark.parametrize("variant,match", (("invalid", "not recognised"),
                                           ("one_dimensional", "not supported in 1D"),
                                           ("rectangular", "requires dx == dy")))
def test_spinor_nine_point_solver_validates_stencil(variant, match):
    cfg = _config("rk4-cuda", reservoir_components=1)
    if variant == "one_dimensional":
        cfg.grid.ndim = 1
    elif variant == "rectangular":
        cfg.grid.ly = 12.0
    basic = SimulationController(cfg)
    cfg.solver.laplacian = "unknown" if variant == "invalid" else "isotropic-9pt"
    with pytest.raises(ValueError, match=match):
        RK4CudaSolver(cfg, basic.grid, basic.model)


@pytest.mark.parametrize("boundary", ("periodic", "closed-interval"))
@pytest.mark.parametrize("real", ("float", "double"))
def test_spinor_nine_point_tiled_sources(boundary, real):
    for builder in (build_spinor_tiled_rhs_source, build_spinor_tiled_stage_source):
        source = builder(real, boundary, 8, 8, laplacian_type="isotropic-9pt")
        assert "inv_6h2" in source
        for offset in ("-pitch-1", "-pitch+1", "+pitch-1", "+pitch+1"):
            assert f"scratch[plane+p{offset}]" in source
        assert "lap[c][part] = ((real)4.0*(" in source
        assert "-20.0*centre" not in source


@pytest.mark.parametrize("phase", ("whole", "first", "second"))
@pytest.mark.parametrize("relaxation", (False, True))
def test_spinor_nine_point_step_source(phase, relaxation):
    source = build_spinor_step_source(
        "double", 16, 8, True, 0, 1, phase=phase, relaxation=relaxation,
        laplacian_type="isotropic-9pt")
    assert "inv_6h2" in source
    assert "lap9[c][part] = ((real)4.0*(" in source
    for offset in ("-pitch-1", "-pitch+1", "+pitch-1", "+pitch+1"):
        assert f"bank[plane+p{offset}]" in source
    assert "kinetic_h*lap_im" in source


def _gpu(use_gpu):
    if not use_gpu or not has_cuda_device():
        pytest.skip("CUDA device unavailable")


@pytest.mark.gpu
def test_spinor_nine_point_differs_from_five_point(use_gpu):
    _gpu(use_gpu)
    cfg = _config("rk4-cuda", reservoir_components=1)
    cfg.solver.laplacian = "isotropic-9pt"
    _, nine, _ = _run(cfg, True)
    cfg.solver.laplacian = "five-point"
    _, five, _ = _run(cfg, True)
    assert np.max(np.abs(nine - five)) > 1e-10


@pytest.mark.gpu
@pytest.mark.parametrize("boundary", ("periodic", "closed-interval"))
@pytest.mark.parametrize("precision", ("single", "double"))
def test_spinor_nine_point_decouples_to_scalar(boundary, precision, use_gpu):
    _gpu(use_gpu)
    cfg = _config("rk4-cuda", precision, reservoir_components=1)
    cfg.grid.grid_type = boundary
    cfg.solver.laplacian = "isotropic-9pt"
    cfg.physics.alpha_2 = 0
    cfg.physics.zeeman = 0
    cfg.physics.te_tm = 0
    cfg.laser.circular_polarization = 1
    cfg.physics.kinetic_relaxation_eta = 0.02
    dtype = np.complex64 if precision == "single" else np.complex128
    x = np.arange(cfg.grid.nx)[None, :]
    y = np.arange(cfg.grid.ny)[:, None]
    wave = ((0.35 + 0.1j) * np.exp(2j * np.pi * (x + 2*y) / 8)).astype(dtype)
    _, spinor, spinor_res = _run(cfg, True, np.stack((wave, np.zeros_like(wave))))
    scalar_cfg = deepcopy(cfg)
    scalar_cfg.physics.spin = "scalar"
    _, scalar, scalar_res = _run(scalar_cfg, True, wave)
    tol = 1e-5 if precision == "single" else 1e-12
    np.testing.assert_allclose(spinor[0], scalar, rtol=tol, atol=tol)
    np.testing.assert_allclose(spinor[1], 0, rtol=0, atol=tol)
    np.testing.assert_allclose(spinor_res[0], scalar_res[0], rtol=tol, atol=tol)


@pytest.mark.gpu
@pytest.mark.parametrize("phase", ("whole", "split", "staged"))
def test_spinor_nine_point_kernel_paths(phase, use_gpu, monkeypatch):
    _gpu(use_gpu)
    import polarism.solver.rk4_cuda_solver as module

    cfg = _config("rk4-cuda", reservoir_components=1)
    cfg.solver.laplacian = "isotropic-9pt"
    cfg.physics.kinetic_relaxation_eta = 0.02
    expected_cfg = deepcopy(cfg)
    _, expected, _ = _run(expected_cfg, True)
    if phase == "staged":
        monkeypatch.setattr(module, "choose_spinor_step_tile", lambda *args: None)
    else:
        monkeypatch.setattr(module, "_prefer_tiled", lambda *args: phase == "whole")
    run, actual, _ = _run(cfg, True)
    assert run.solver._spinor_step_phases == {
        "whole": ("whole",), "split": ("first", "second"), "staged": ()}[phase]
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.gpu
def test_spinor_nine_point_graphs_match(use_gpu):
    _gpu(use_gpu)
    cfg = _config("rk4-cuda", graphs=False, reservoir_components=1)
    cfg.solver.laplacian = "isotropic-9pt"
    _, expected, _ = _run(cfg, True)
    cfg.solver.cuda_graphs = True
    run, actual, _ = _run(cfg, True)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    assert run.solver._spinor_graphs
