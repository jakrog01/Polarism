"""Regression coverage for profile sampling, lattice wells and potential fields."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from polarism import create_envelope, create_profile
from polarism.config.simulation_parameters import GridParameters, PotentialParameters
from polarism.config.validation import ConfigValidationError, validate_config
from polarism.compute_engine import compute_engine
from polarism.grid.create_grid import create_grid
from polarism.potential.create_potential import create_potential
from polarism.potential.potential_registry import available_potentials
from polarism.profiles import available_profiles
from tests.unit.conftest import grid, small_config


@pytest.mark.parametrize("grid_type", ["periodic", "closed-interval"])
def test_file_default_extent_round_trips_grid_cells_in_two_dimensions(tmp_path, grid_type):
    compute_engine.xp = np
    mesh_config = GridParameters(nx=30, ny=17, lx=20.1, ly=17.3, grid_type=grid_type)
    mesh = create_grid(mesh_config)
    data = np.arange(np.prod(mesh.shape), dtype=float).reshape(mesh.shape)
    path = tmp_path / "cells.npy"
    np.save(path, data)

    np.testing.assert_array_equal(create_profile({"type": "file", "path": str(path)}, mesh), data)


@pytest.mark.parametrize("grid_type", ["periodic", "closed-interval"])
def test_file_default_extent_round_trips_grid_cells_in_one_dimension(tmp_path, grid_type):
    compute_engine.xp = np
    mesh = create_grid(GridParameters(ndim=1, nx=30, lx=20.1, grid_type=grid_type))
    data = np.linspace(0.0, 1.0, mesh.nx)
    path = tmp_path / "line.npy"
    np.save(path, data)

    np.testing.assert_array_equal(create_profile({"type": "file", "path": str(path)}, mesh), data)


def test_file_explicit_extent_keeps_bounds_and_last_sample(tmp_path):
    compute_engine.xp = np
    mesh = create_grid(GridParameters(ndim=1, nx=30, lx=20.1, grid_type="closed-interval"))
    data = np.linspace(0.0, 1.0, 30)
    path = tmp_path / "explicit.npy"
    np.save(path, data)

    actual = create_profile({"type": "file", "path": str(path), "extent": [-10.05, 10.05]}, mesh)
    np.testing.assert_array_equal(actual, data)


def test_file_explicit_extent_retains_box_sampling_on_periodic_grid(tmp_path):
    compute_engine.xp = np
    mesh = create_grid(GridParameters(ndim=1, nx=30, lx=20.1, grid_type="periodic"))
    data = np.linspace(0.0, 1.0, 30)
    path = tmp_path / "box.npy"
    np.save(path, data)

    actual = create_profile({"type": "file", "path": str(path), "extent": [-10.05, 10.05]}, mesh)
    expected = np.interp(mesh.X, np.linspace(-10.05, 10.05, 30), data)
    np.testing.assert_allclose(actual, expected, atol=1e-15)
    assert not np.array_equal(actual, data)


def test_file_single_cell_axis_requires_explicit_extent(tmp_path):
    compute_engine.xp = np
    mesh = create_grid(GridParameters(ndim=1, nx=1, lx=20.0, grid_type="periodic"))
    path = tmp_path / "singleton.npy"
    np.save(path, np.array([0.0, 1.0]))

    with pytest.raises(ValueError, match="explicit extent"):
        create_profile({"type": "file", "path": str(path)}, mesh)
    np.testing.assert_array_equal(
        create_profile({"type": "file", "path": str(path), "extent": [-10, 10]}, mesh),
        np.array([0.5]),
    )


def test_broad_lattice_matches_distant_site_reference():
    mesh = grid(nx=11, ny=11, grid_type="closed-interval")
    spec = {"type": "lattice", "lattice": "square", "constant": 2.0, "width": 10.0}
    actual = create_profile(spec, mesh)
    sites = 2.0 * np.arange(-100, 101)
    for row, col in ((5, 5), (0, 0)):
        x = float(mesh.X[row, col])
        y = float(mesh.Y[row, col])
        reference = np.exp(-0.5 * ((sites[:, None] - x) ** 2 + (sites[None, :] - y) ** 2) / 100.0).sum()
        assert actual[row, col] == pytest.approx(reference, abs=1e-10)


def test_lattice_disorder_stays_with_site_when_a_defect_is_added():
    mesh = grid(nx=21, ny=21, grid_type="closed-interval")
    spec = {"type": "lattice", "lattice": "square", "constant": 2.0,
            "width": 0.3, "disorder": 0.2, "seed": 7}
    full = create_profile(spec, mesh)
    missing = create_profile({**spec, "defects": [[0, 0, 0]]}, mesh)
    contribution = (full - missing)[10, 10] * np.exp(-0.5 * (mesh.X ** 2 + mesh.Y ** 2) / spec["width"] ** 2)

    np.testing.assert_allclose(full - missing, contribution, atol=1e-14)


def test_scaled_profile_rejects_overflow(monkeypatch):
    def constant_two(mesh, params, xp):
        return xp.full(mesh.shape, 2.0)

    constant_two.params = ()
    mesh = grid()
    monkeypatch.setitem(available_profiles, "review-constant-two", constant_two)
    with pytest.raises(ValueError, match="Scaled profile.*finite"):
        create_profile({"type": "review-constant-two", "amplitude": 1e308}, mesh)


def test_supergaussian_large_order_does_not_warn_about_overflow():
    mesh = grid(nx=11, ny=11, grid_type="closed-interval")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        actual = create_profile({"type": "supergaussian", "sigma": 0.001, "order": 1000}, mesh)
    assert actual[5, 5] == 1.0
    assert actual[0, 0] == 0.0


def test_numpy_scalar_profile_and_envelope_spec_values():
    mesh = grid(nx=11, ny=11, grid_type="closed-interval")
    profile = create_profile({"type": "supergaussian", "sigma": np.float32(2),
                              "order": np.int64(2), "amplitude": np.float32(3)}, mesh)
    assert profile[5, 5] == 3.0
    lattice = create_profile({"type": "lattice", "lattice": "square", "constant": np.float32(2),
                              "width": np.float32(0.3), "seed": np.int64(4),
                              "defects": [[np.int64(0), np.int64(0), np.int64(0)]]}, mesh)
    assert np.isfinite(lattice).all()
    assert create_envelope({"type": "step", "t0": np.int64(2)})(2) == 1.0
    assert create_envelope({"type": "gaussian-pulses", "center": np.float32(2),
                            "sigma": np.float32(0.5), "count": np.int64(1)})(2) == 1.0


@pytest.mark.parametrize("value", [True, np.bool_(True), float("nan")])
def test_invalid_numeric_profile_spec_values_still_fail(value):
    with pytest.raises(ValueError, match="profile.amplitude"):
        create_profile({"type": "uniform", "amplitude": value}, grid())


@pytest.mark.parametrize("field,value", [("w1", 0), ("V1", float("nan")),
                                         ("order", float("inf")), ("potential_type", "missing")])
def test_config_rejects_invalid_potential_fields(field, value):
    cfg = small_config()
    setattr(cfg.potential, field, value)
    with pytest.raises(ConfigValidationError, match=f"potential.{field}"):
        validate_config(cfg)


@pytest.mark.parametrize("kind", ["shape", "integer", "bool", "nan", "inf"])
def test_create_potential_rejects_invalid_plugin_fields(monkeypatch, kind):
    mesh = grid()

    def invalid_field(X, Y, cfg):
        if kind == "shape":
            return np.zeros((3, 3))
        if kind == "integer":
            return np.zeros(X.shape, dtype=np.int64)
        if kind == "bool":
            return np.zeros(X.shape, dtype=bool)
        if kind == "nan":
            return np.full(X.shape, np.nan)
        return np.full(X.shape, np.inf + 1j)

    monkeypatch.setitem(available_potentials, "review-invalid-field", invalid_field)
    with pytest.raises(ValueError, match="shape|floating|finite"):
        create_potential(PotentialParameters(potential_type="review-invalid-field"), mesh)


def test_create_potential_accepts_finite_complex_field(monkeypatch):
    mesh = grid()

    def complex_field(X, Y, cfg):
        return np.full(X.shape, 1.0 + 2.0j)

    monkeypatch.setitem(available_potentials, "review-complex-field", complex_field)
    actual = create_potential(PotentialParameters(potential_type="review-complex-field"), mesh)
    np.testing.assert_array_equal(actual, np.full(mesh.shape, 1.0 + 2.0j))
