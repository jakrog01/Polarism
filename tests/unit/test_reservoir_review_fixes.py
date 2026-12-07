"""Regression checks for reservoir shapes, diffusion, state, and result names."""

from pathlib import Path
import runpy

import numpy as np
import pytest

from polarism.compute_engine import compute_engine
from polarism.config.simulation_parameters import GridParameters, PhysicsConstants, ReservoirParameters
from polarism.grid.create_grid import create_grid
from polarism.reservoir.double_reservoir import DoubleReservoir
from polarism.reservoir.laplacian import real_laplacian
from polarism.reservoir.no_reservoir import NoReservoir
from polarism.reservoir.quadratic_double_reservoir import QuadraticDoubleReservoir
from polarism.reservoir.reservoir_registry import available_reservoirs
from polarism.reservoir.single_reservoir import SingleReservoir
from polarism.results.storage.base_storage import BaseStorage


MODELS = (SingleReservoir, DoubleReservoir, QuadraticDoubleReservoir)


def make_grid(shape=(3, 4), boundary="periodic"):
    compute_engine.xp = np
    if len(shape) == 1:
        return create_grid(GridParameters(ndim=1, nx=shape[0], lx=9.0, grid_type=boundary))
    return create_grid(GridParameters(ndim=2, ny=shape[0], nx=shape[1], ly=9.0, lx=8.0, grid_type=boundary))


def reference_laplacian(field, dx, dy, boundary):
    result = np.zeros_like(field)
    spatial = field.shape
    for location in np.ndindex(spatial):
        for axis, spacing in enumerate((dx,) if dy is None else (dy, dx)):
            neighbors = []
            for offset in (-1, 1):
                coordinate = list(location)
                value = location[axis] + offset
                if boundary == "periodic":
                    coordinate[axis] = value % spatial[axis]
                else:
                    coordinate[axis] = abs(value) if value < 0 else 2 * spatial[axis] - 2 - value if value >= spatial[axis] else value
                neighbors.append(field[tuple(coordinate)])
            result[location] += (neighbors[0] - 2 * field[location] + neighbors[1]) / spacing**2
    return result


@pytest.mark.parametrize("model", MODELS)
def test_shared_spinor_direct_rhs_and_step_use_total_density(model):
    mesh = make_grid()
    physics = PhysicsConstants(spin="spinor")
    reservoir = model(ReservoirParameters(components=1), physics, mesh)
    state = tuple(np.full((1, 1, *mesh.shape), index + 1.0) for index in range(len(reservoir.state_names)))
    reservoir.set_state(state)
    psi = np.empty((1, 2, *mesh.shape), dtype=complex)
    psi[:, 0] = 1 + 0j
    psi[:, 1] = 2 + 0j
    total = np.full((1, 1, *mesh.shape), 5.0)
    direct = reservoir.get_derivatives(psi, 0.1, reservoir.get_state())
    supplied = reservoir.get_derivatives(psi[:, :1], 0.1, reservoir.get_state(), rho=total)
    assert all(value.shape == state[0].shape for value in direct)
    for actual, expected in zip(direct, supplied):
        np.testing.assert_allclose(actual, expected)
    initial = reservoir.get_state()
    midpoint = tuple(value + 0.005 * slope for value, slope in zip(initial, supplied))
    second = reservoir.get_derivatives(psi[:, :1], 0.1, midpoint, rho=total)
    expected_step = tuple(np.maximum(value + 0.01 * slope, 0) for value, slope in zip(initial, second))
    reservoir.step(0.01, psi, 0.1)
    for actual, expected in zip(reservoir.get_state(), expected_step):
        np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("model", MODELS)
def test_scalar_pump_and_invalid_input_shapes(model):
    mesh = make_grid()
    reservoir = model(ReservoirParameters(), PhysicsConstants(), mesh)
    psi = np.zeros((1, 1, *mesh.shape), dtype=complex)
    state = reservoir.get_state()
    scalar = reservoir.get_derivatives(psi, 0.1, state)
    array = reservoir.get_derivatives(psi, np.full(mesh.shape, 0.1), state)
    for actual, expected in zip(scalar, array):
        np.testing.assert_allclose(actual, expected)
    reservoir.step(0.01, psi, 0.1)
    with pytest.raises(ValueError, match="must broadcast to reservoir state shape"):
        reservoir.get_derivatives(psi, np.ones((mesh.shape[0] - 1, mesh.shape[1])), state)
    with pytest.raises(ValueError, match="rho shape"):
        reservoir.get_derivatives(psi, 0.1, state, rho=np.ones(mesh.shape))


@pytest.mark.parametrize("model", MODELS)
def test_set_state_exact_arity_and_nonnegative_clipping(model):
    mesh = make_grid()
    reservoir = model(ReservoirParameters(), PhysicsConstants(), mesh)
    original = reservoir.get_state()
    for invalid in (original[:-1], (*original, original[0])):
        with pytest.raises(ValueError, match="requires .* fields; got"):
            reservoir.set_state(invalid)
        assert all(current is saved for current, saved in zip(reservoir.get_state(), original))
    reservoir.set_state(tuple(np.full_like(field, -3.0) for field in original))
    assert all(np.count_nonzero(field) == 0 for field in reservoir.get_state())


@pytest.mark.parametrize("shape", [(2,), (5,), (2, 2), (2, 5), (5, 2), (6, 7)])
@pytest.mark.parametrize("boundary", ["periodic", "closed-interval"])
def test_real_laplacian_matches_independent_axis_reference(shape, boundary):
    field = np.arange(np.prod(shape), dtype=float).reshape(shape) ** 2 + np.arange(np.prod(shape)).reshape(shape) % 3
    dx, dy = 0.7, None if len(shape) == 1 else 1.3
    actual = real_laplacian(field, np, dx, dy, boundary)
    expected = reference_laplacian(field, dx, dy, boundary)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("model,active_name", [(DoubleReservoir, "A"), (QuadraticDoubleReservoir, "R")])
@pytest.mark.parametrize("boundary", ["periodic", "closed-interval"])
def test_active_and_inactive_diffusion_use_distinct_coefficients(model, active_name, boundary):
    mesh = make_grid((3, 4), boundary)
    physics = PhysicsConstants(gamma_A=0, gamma_R=0, gamma_I=0, R=0, R_IA=0, R_AI=0, kappa=0,
                               reservoir_diffusion_A=0.11, reservoir_diffusion_R=0.17, reservoir_diffusion_I=0.31)
    reservoir = model(ReservoirParameters(), physics, mesh)
    active = np.arange(12.0).reshape(1, 1, 3, 4) ** 2
    inactive = np.flip(active, axis=-1).copy()
    psi = np.zeros_like(active, dtype=complex)
    derivatives = reservoir.get_derivatives(psi, 0.0, (active, inactive))
    active_coefficient = physics.reservoir_diffusion_A if active_name == "A" else physics.reservoir_diffusion_R
    np.testing.assert_allclose(derivatives[0][0, 0], active_coefficient * reference_laplacian(active[0, 0], mesh.dx, mesh.dy, boundary))
    np.testing.assert_allclose(derivatives[1][0, 0], physics.reservoir_diffusion_I * reference_laplacian(inactive[0, 0], mesh.dx, mesh.dy, boundary))


def test_no_reservoir_empty_state_forms():
    empty = NoReservoir(ReservoirParameters(), PhysicsConstants(), make_grid())
    empty.set_state(())
    empty.set_state([])
    with pytest.raises(ValueError, match="exactly 0 state fields"):
        empty.set_state((np.zeros((1, 1, 3, 4)),))


@pytest.mark.parametrize("model,names", [(SingleReservoir, ("nR", "nR_max")),
                                         (DoubleReservoir, ("nA", "nI", "nA_max", "nI_max")),
                                         (QuadraticDoubleReservoir, ("nR", "nI", "nR_max", "nI_max"))])
def test_reservoir_result_names(model, names):
    reservoir = model(ReservoirParameters(expose_results=True), PhysicsConstants(), make_grid())
    assert tuple(node.name for node in reservoir.make_result_nodes()) == names


def test_result_storage_records_reservoir_component_axis(tmp_path):
    class MemoryStorage(BaseStorage):
        def dump_batch(self):
            pass

        def write_static(self, name, field):
            pass

        def finalize(self):
            pass

    reservoir = SingleReservoir(ReservoirParameters(components=2), PhysicsConstants(spin="spinor"), make_grid())
    node = reservoir.make_result_nodes()[0]
    field = node.compute_fn()
    storage = MemoryStorage(tmp_path, 10)
    storage.components = 2
    storage.reservoir_components = 2
    storage.add_to_batch(0.0, [node], cached={node.name: (field, None)})
    assert storage.dataset_metadata("nR", field=True)["dims"] == ["time", "component", "y", "x"]


def test_example_plugin_reset_supports_batches(monkeypatch):
    monkeypatch.setattr(available_reservoirs, "register", lambda name: lambda cls: cls)
    path = Path(__file__).resolve().parents[2] / "examples/plugins/polarism_plugins/reservoir/slow_single.py"
    plugin = runpy.run_path(str(path))["SlowSingleReservoir"](ReservoirParameters(), PhysicsConstants(), make_grid())
    plugin.reset(batch_size=2)
    assert plugin.get_state()[0].shape == (2, 1, 3, 4)
    assert plugin.get_reservoir_density().shape == (2, 3, 4)
    plugin.step(0.01, np.zeros((2, 1, 3, 4), dtype=complex), 0.1)
    assert np.all(plugin.get_state()[0] > 0)
