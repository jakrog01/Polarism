"""Regression cases for grid metadata and deterministic starting fields."""
from __future__ import annotations

import h5py
import numpy as np
import pytest

from polarism.compute_engine import compute_engine
from polarism.config.simulation_parameters import GridParameters, InitialConditionParameters
from polarism.config.validation import ConfigValidationError, validate_config
from polarism.grid import create_grid
from polarism.grid.closed_interval_grid import ClosedIntervalGrid
from polarism.grid.grid_registry import available_grids, register_grid
from polarism.grid.periodic_grid import PeriodicGrid
from polarism.initial_condition import available_initial_conditions, create_initial_condition
from polarism.initial_condition.builtin_initial_conditions import from_file
from polarism.simulation_state import SimulationState
from tests.unit.conftest import small_config


def make_grid(grid_type="periodic", *, nx=7, ny=4, lx=14.0, ly=6.0, ndim=2):
    compute_engine.xp = np
    return create_grid(GridParameters(
        grid_type=grid_type, nx=nx, ny=ny, lx=lx, ly=ly, ndim=ndim,
    ))


@pytest.mark.parametrize("grid_type", ["periodic", "closed-interval"])
@pytest.mark.parametrize("ny", [4, 5])
def test_rectangular_grid_y_axis_uses_its_own_length_and_spacing(grid_type, ny):
    grid = make_grid(grid_type, ny=ny)
    dx = 14.0 / (7 if grid_type == "periodic" else 6)
    dy = 6.0 / (ny if grid_type == "periodic" else ny - 1)
    x = ((np.arange(7) - 3) * dx if grid_type == "periodic"
         else np.linspace(-7, 7, 7))
    y = ((np.arange(ny) - (ny - 1) / 2) * dy if grid_type == "periodic"
         else np.linspace(-3, 3, ny))
    kx = 2 * np.pi * np.fft.fftfreq(7, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(ny, d=dy)
    assert grid.shape == (ny, 7)
    assert grid.spacing == (dy, dx)
    np.testing.assert_allclose(grid.X, np.broadcast_to(x, grid.shape))
    np.testing.assert_allclose(grid.Y, np.broadcast_to(y[:, None], grid.shape))
    np.testing.assert_allclose(grid.kx, kx)
    np.testing.assert_allclose(grid.ky, ky)
    np.testing.assert_allclose(grid.KX, np.broadcast_to(kx, grid.shape))
    np.testing.assert_allclose(grid.KY, np.broadcast_to(ky[:, None], grid.shape))
    np.testing.assert_allclose(grid.k_squared, kx[None, :] ** 2 + ky[:, None] ** 2)


def test_closed_interval_two_nodes_and_one_dimensional_endpoints():
    grid = make_grid("closed-interval", nx=2, ny=2)
    np.testing.assert_array_equal(grid.X, [[-7, 7], [-7, 7]])
    np.testing.assert_array_equal(grid.Y, [[-3, -3], [3, 3]])
    assert np.isfinite(grid.k_squared).all()
    line = make_grid("closed-interval", nx=7, ndim=1)
    np.testing.assert_allclose(line.X, np.linspace(-7, 7, 7))
    np.testing.assert_allclose(line.kx, 2 * np.pi * np.fft.fftfreq(7, d=14 / 6))


@pytest.mark.parametrize("changes,match", [
    ({"grid__nx": 1, "grid__grid_type": "closed-interval"}, "grid.nx must be >= 2"),
    ({"grid__ny": 1, "grid__grid_type": "closed-interval"}, "grid.ny must be >= 2"),
    ({"grid__grid_type": "absent-grid"}, "grid.grid_type: unknown name"),
    ({"grid__lx": float("nan")}, "grid.lx must be a finite number"),
    ({"grid__ly": float("inf")}, "grid.ly must be a finite number"),
    ({"grid__nx": 16.0}, "grid.nx must be an integer"),
    ({"grid__ny": np.float64(16)}, "grid.ny must be an integer"),
])
def test_grid_validation_rejects_invalid_values(changes, match):
    with pytest.raises(ConfigValidationError, match=match):
        validate_config(small_config(**changes))


@pytest.mark.parametrize("base,boundary", [
    (PeriodicGrid, "periodic"),
    (ClosedIntervalGrid, "closed-interval"),
])
def test_plugin_subclass_keeps_registered_grid_type(base, boundary):
    class LabelledGrid(base):
        pass

    name = f"review-labelled-{boundary}"
    register_grid(name)(LabelledGrid)
    try:
        grid = make_grid(name)
        assert grid.grid_type == name
        assert grid.boundary == boundary
    finally:
        available_grids.pop(name, None)


def test_file_rejects_nonfinite_arrays_and_expands_home(tmp_path, monkeypatch):
    grid = make_grid()
    monkeypatch.setenv("HOME", str(tmp_path))
    valid = np.ones(grid.shape)
    np.save(tmp_path / "field.npy", valid)
    loaded = create_initial_condition(
        grid, InitialConditionParameters(type="file", path="~/field.npy"), np, np.complex128,
    )
    np.testing.assert_array_equal(loaded, valid)
    for value in (np.nan, np.inf):
        field = valid.copy()
        field[0, 0] = value
        path = tmp_path / "nonfinite.npy"
        np.save(path, field)
        with pytest.raises(ValueError, match="non-finite"):
            from_file(grid, InitialConditionParameters(type="file", path=str(path)), np, np.complex128)


def test_file_reports_missing_dims_and_corrupt_hdf5(tmp_path):
    grid = make_grid()
    missing_dims = tmp_path / "missing-dims.h5"
    with h5py.File(missing_dims, "w") as h5:
        h5.create_dataset("fields/psi", data=np.zeros((1, 1, *grid.shape)))
    with pytest.raises(ValueError, match="no 'dims' attribute"):
        create_initial_condition(
            grid, InitialConditionParameters(type="file", path=str(missing_dims)), np, np.complex128,
        )
    corrupt = tmp_path / "corrupt.h5"
    corrupt.write_bytes(b"not an HDF5 file")
    with pytest.raises(ValueError, match="not a readable HDF5 file"):
        create_initial_condition(
            grid, InitialConditionParameters(type="file", path=str(corrupt)), np, np.complex128,
        )


def test_factory_rejects_scalar_and_nonfinite_plugin_fields(monkeypatch):
    grid = make_grid()
    monkeypatch.setitem(available_initial_conditions, "review-scalar", lambda *args: 1.0)
    monkeypatch.setitem(available_initial_conditions, "review-nan", lambda *args: np.full(grid.shape, np.nan))
    with pytest.raises(TypeError, match="array with a shape"):
        create_initial_condition(grid, InitialConditionParameters(type="review-scalar"), np, np.complex128)
    with pytest.raises(ValueError, match="non-finite"):
        create_initial_condition(grid, InitialConditionParameters(type="review-nan"), np, np.complex128)


def test_registry_override_of_zero_is_evaluated():
    grid = make_grid()
    replacement = lambda *args: np.ones(grid.shape)
    original = available_initial_conditions["zero"]
    try:
        available_initial_conditions.register("zero", override=True)(replacement)
        field = create_initial_condition(grid, InitialConditionParameters(type="zero"), np, np.complex128)
        np.testing.assert_array_equal(field, np.ones(grid.shape))
    finally:
        available_initial_conditions["zero"] = original


def test_spinor_scalar_and_two_component_plugin_branches(monkeypatch):
    grid = make_grid()
    scalar = np.full(grid.shape, 2 + 3j)
    pair = np.stack((scalar, np.full(grid.shape, 5 - 1j)))
    monkeypatch.setitem(available_initial_conditions, "review-scalar-field", lambda *args: scalar)
    monkeypatch.setitem(available_initial_conditions, "review-spinor-field", lambda *args: pair)
    scalar_state = SimulationState(
        grid, eps=0, components=2, initial_condition=InitialConditionParameters(type="review-scalar-field"),
    )
    np.testing.assert_array_equal(scalar_state.field[0, 0], scalar)
    np.testing.assert_array_equal(scalar_state.field[0, 1], np.zeros(grid.shape))
    pair_state = SimulationState(
        grid, eps=0, components=2, initial_condition=InitialConditionParameters(type="review-spinor-field"),
    )
    np.testing.assert_array_equal(pair_state.field[0], pair)
    with pytest.raises(ValueError, match="scalar state requires a scalar initial condition"):
        SimulationState(grid, eps=0, components=1,
                        initial_condition=InitialConditionParameters(type="review-spinor-field"))


@pytest.mark.parametrize("grid_type", ["periodic", "closed-interval"])
def test_builtin_plane_wave_and_vortex_feed_only_plus_component(grid_type):
    grid = make_grid(grid_type)
    x = np.broadcast_to((np.arange(7) - 3) * 2 if grid_type == "periodic"
                        else np.linspace(-7, 7, 7), grid.shape)
    y = np.broadcast_to(((np.arange(4) - 1.5) * 1.5 if grid_type == "periodic"
                         else np.linspace(-3, 3, 4))[:, None], grid.shape)
    wave = SimulationState(
        grid, eps=0, components=2,
        initial_condition=InitialConditionParameters(type="plane-wave", amplitude=1.5, kx=0.3, ky=-0.7),
    )
    np.testing.assert_allclose(wave.field[0, 0], 1.5 * np.exp(1j * (0.3 * x - 0.7 * y)))
    np.testing.assert_array_equal(wave.field[0, 1], np.zeros(grid.shape))
    radius = np.hypot(x - 0.4, y + 0.6)
    vortex = SimulationState(
        grid, eps=0, components=2,
        initial_condition=InitialConditionParameters(
            type="vortex", amplitude=2, x0=0.4, y0=-0.6, core_width=1.7, charge=-2,
        ),
    )
    expected = 2 * np.tanh(radius / 1.7) * np.exp(-2j * np.arctan2(y + 0.6, x - 0.4))
    np.testing.assert_allclose(vortex.field[0, 0], expected)
    np.testing.assert_array_equal(vortex.field[0, 1], np.zeros(grid.shape))


@pytest.mark.parametrize("batched", [False, True])
def test_spinor_results_select_member_zero_and_frame(tmp_path, batched):
    grid = make_grid()
    field = np.arange(3 * 2 * np.prod(grid.shape)).reshape(3, 2, *grid.shape).astype(complex)
    field += 1j * field
    saved = np.stack((field, field + 1000), axis=1) if batched else field
    path = tmp_path / "results.h5"
    with h5py.File(path, "w") as h5:
        dataset = h5.create_dataset("fields/psi", data=saved)
        dataset.attrs["dims"] = (["time", "member", "component", "y", "x"] if batched
                                 else ["time", "component", "y", "x"])
    for frame in (-3, -2, 1):
        loaded = create_initial_condition(
            grid, InitialConditionParameters(type="file", path=str(path), frame=frame), np, np.complex128,
        )
        np.testing.assert_array_equal(loaded, field[frame])
    with pytest.raises(ValueError, match="outside"):
        create_initial_condition(
            grid, InitialConditionParameters(type="file", path=str(path), frame=-4), np, np.complex128,
        )


def test_spinor_checkpoint_preserves_both_components_and_ignores_frame(tmp_path):
    grid = make_grid()
    field = np.stack((np.ones(grid.shape), np.full(grid.shape, 4j)))
    path = tmp_path / "checkpoint.h5"
    with h5py.File(path, "w") as h5:
        h5.attrs["checkpoint_version"] = 2
        h5.create_dataset("field", data=np.stack((field, field + 10)))
    state = SimulationState(
        grid, eps=0, components=2,
        initial_condition=InitialConditionParameters(type="file", path=str(path), frame=999),
    )
    np.testing.assert_array_equal(state.field[0], field)


def test_spinor_npy_field_is_cast_and_used_in_one_dimensional_state(tmp_path):
    grid = make_grid(nx=5, ndim=1)
    field = np.stack((np.full(grid.shape, 1 + 2j), np.full(grid.shape, 3 - 4j)))
    path = tmp_path / "field.npy"
    np.save(path, field)
    state = SimulationState(
        grid, eps=0, precision="single", components=2,
        initial_condition=InitialConditionParameters(type="file", path=str(path)),
    )
    assert state.field.dtype == np.complex64
    np.testing.assert_array_equal(state.field[0], field.astype(np.complex64))
