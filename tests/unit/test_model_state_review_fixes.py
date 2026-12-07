"""Regressions for model, state, dispersion, and backend contracts."""

from types import SimpleNamespace

import numpy as np
import pytest

import polarism.compute_engine as engine_module
from polarism.compute_engine import ComputeEngine
from polarism.config.batch_physics import BatchPhysics
from polarism.config.simulation_parameters import (ComputeEngineParameters, GridParameters,
                                                   InitialConditionParameters, PhysicsConstants,
                                                   ReservoirParameters)
from polarism.dispersion import Dispersion, ParabolicDispersion, spinor_matrix_exponential
from polarism.grid.closed_interval_grid import ClosedIntervalGrid
from polarism.grid.periodic_grid import PeriodicGrid
from polarism.model import CoherentDrive, Model
from polarism.model_terms import CudaSnippet, Term
from polarism.noise.initial_field import make_initial_psi
from polarism.reservoir.laplacian import real_laplacian
from polarism.reservoir.single_reservoir import SingleReservoir
from polarism.simulation_state import SimulationState


def grid(ndim=1, boundary="periodic", nx=8, ny=6, lx=8.0, ly=9.0):
    cfg = GridParameters(ndim=ndim, nx=nx, ny=ny, lx=lx, ly=ly)
    return (PeriodicGrid if boundary == "periodic" else ClosedIntervalGrid)(cfg)


class FixedReservoir:
    def __init__(self, active=0, inactive=0):
        self.active = active
        self.inactive = inactive

    def get_derivatives(self, field, pump, state, rho=None):
        return ()

    def get_active_density(self, state):
        return self.active

    def get_inactive_density(self, state):
        return self.inactive


def model(mesh, physics=None, reservoir=None, **kwargs):
    constants = physics or PhysicsConstants()
    return Model(mesh, BatchPhysics(constants, {}, np, ndim=mesh.ndim), "double",
                 np.zeros(mesh.shape), lambda t: 0.0,
                 reservoir or FixedReservoir(), None, **kwargs)


def test_optional_cap_and_missing_static_potential():
    mesh = grid()
    dynamic = model(mesh, potential_static=np.arange(mesh.nx),
                    potential_envelope=lambda t: 2 * t)
    np.testing.assert_array_equal(dynamic.potential_at(1.5), 3 * np.arange(mesh.nx))
    with pytest.raises(ValueError, match="potential_static"):
        model(mesh, potential_envelope=lambda t: t).potential_at(1)


def test_dispersion_spatial_x_broadcast_and_batch_matrix():
    mesh = grid(ndim=2)

    class XEnergy(Dispersion):
        def energy(self, grid, physics):
            return grid.kx ** 2 / 2

    constants = PhysicsConstants()
    batch = BatchPhysics(constants, {"zeeman": [0.2, -0.3],
                                   "te_tm": [0.1, 0.4]}, np, ndim=2)
    matrix = XEnergy().matrix(mesh, batch, 2)
    assert matrix.shape == (2, 2, 2, *mesh.shape)
    for member, (z, beta) in enumerate(((0.2, 0.1), (-0.3, 0.4))):
        base = np.broadcast_to(mesh.kx ** 2 / 2, mesh.shape)
        np.testing.assert_allclose(matrix[member, 0, 0], base + z / 2)
        np.testing.assert_allclose(matrix[member, 1, 1], base - z / 2)
        np.testing.assert_allclose(matrix[member, 0, 1], beta * (mesh.KX - 1j * mesh.KY) ** 2)
        np.testing.assert_allclose(matrix[member, 1, 0], matrix[member, 0, 1].conj())
    assert XEnergy().matrix(mesh, batch, 1).shape == (2, 1, 1, *mesh.shape)
    with pytest.raises(ValueError, match="components"):
        XEnergy().matrix(mesh, batch, 3)


def test_batched_parabolic_matrix_and_exponential():
    mesh = grid(ndim=2)
    values = {"hbar": [0.6, 0.8], "m_eff": [0.2, 0.5],
              "zeeman": [0.3, 0], "te_tm": [0.1, 0]}
    batch = BatchPhysics(PhysicsConstants(), values, np, ndim=2)
    matrix = ParabolicDispersion().matrix(mesh, batch, 2)
    propagator = spinor_matrix_exponential(matrix, batch.get("hbar"), 0.07, np)
    for member in range(2):
        energy = values["hbar"][member] ** 2 * mesh.k_squared / (2 * values["m_eff"][member])
        np.testing.assert_allclose(matrix[member, 0, 0], energy + values["zeeman"][member] / 2)
        np.testing.assert_allclose(matrix[member, 1, 1], energy - values["zeeman"][member] / 2)
        np.testing.assert_allclose(matrix[member, 0, 1],
                                   values["te_tm"][member] * (mesh.KX - 1j * mesh.KY) ** 2)
        for iy, ix in ((0, 0), (1, 2), (3, 4)):
            hamiltonian = matrix[member, :, :, iy, ix]
            eigenvalues, vectors = np.linalg.eigh(hamiltonian)
            expected = (vectors * np.exp(-1j * eigenvalues * 0.07 / values["hbar"][member])) @ vectors.conj().T
            np.testing.assert_allclose(propagator[member, :, :, iy, ix], expected, atol=1e-14)
            np.testing.assert_allclose(propagator[member, :, :, iy, ix].conj().T
                                       @ propagator[member, :, :, iy, ix], np.eye(2), atol=1e-14)


def test_laplacian_buffer_reallocates_for_dtype_change():
    mesh = grid()
    reference = model(mesh)
    field = np.arange(mesh.nx, dtype=np.float64).reshape(1, 1, -1) * (1 + 1j)
    reference.rhs(field.astype(np.complex64), (), 0)
    actual, _ = reference.rhs(field, (), 0)
    fresh, _ = model(mesh).rhs(field, (), 0)
    assert reference._laplacian_buf.dtype == np.complex128
    np.testing.assert_array_equal(actual, fresh)


def test_failed_configure_retains_engine_state(monkeypatch):
    engine = ComputeEngine()
    good = ComputeEngineParameters(use_gpu=False)
    engine.configure(good)
    fake_cuda = SimpleNamespace(runtime=SimpleNamespace(getDeviceCount=lambda: 1),
                                Device=lambda index: None)
    monkeypatch.setattr(engine_module, "cp", SimpleNamespace(cuda=fake_cuda))
    monkeypatch.setattr(engine_module, "CUPY_AVAILABLE", True)
    monkeypatch.setattr(engine_module, "has_cuda_device", lambda: True)
    with pytest.raises(ValueError, match="out of range"):
        engine.configure(ComputeEngineParameters(use_gpu=True, gpu_device=-1))
    assert engine.config is good
    assert engine.xp is np
    assert engine.use_gpu is False


def test_to_cpu_transfers_device_value_after_cpu_configure(monkeypatch):
    class DeviceArray:
        def get(self):
            return np.array([3, 4])

        def __array__(self, dtype=None):
            raise TypeError("implicit host conversion forbidden")

    engine = ComputeEngine()
    engine.configure(ComputeEngineParameters(use_gpu=False))
    monkeypatch.setattr(engine_module, "cp", SimpleNamespace(ndarray=DeviceArray))
    monkeypatch.setattr(engine_module, "CUPY_AVAILABLE", True)
    np.testing.assert_array_equal(engine.to_cpu(DeviceArray()), [3, 4])
    np.testing.assert_array_equal(engine.to_gpu([1, 2]), [1, 2])
    assert engine.to_cpu(2).shape == ()


def test_gpu_request_without_cupy_falls_back_to_cpu(monkeypatch, capsys):
    engine = ComputeEngine()
    monkeypatch.setattr(engine_module, "CUPY_AVAILABLE", False)
    request = ComputeEngineParameters(use_gpu=True)
    engine.configure(request)
    assert engine.config is request
    assert engine.xp is np
    assert engine.use_gpu is False
    assert "falling back to CPU" in capsys.readouterr().err


def test_state_streams_cache_and_dtype():
    mesh = grid()
    state = SimulationState(mesh, seed=5, batch_size=3, components=2, precision="single")
    assert state.psi.shape == (3, 2, mesh.nx)
    assert not np.array_equal(state.psi[0, 0], state.psi[0, 1])
    assert not np.array_equal(state.psi[0, 0], state.psi[1, 0])
    next_seed = SimulationState(mesh, seed=6, components=2, precision="single")
    assert not np.array_equal(state.psi[0, 1], next_seed.psi[0])
    expected = make_initial_psi(np, mesh.shape, mesh.spacing, 1e-3, seed=5,
                                cdtype=np.complex64, rdtype=np.float32)
    np.testing.assert_array_equal(state.psi[0, 0], expected)
    spectral = np.fft.fft(state.psi, axis=-1)
    state.psi_k = spectral
    state.psi = None
    assert state.psi_k.dtype == np.complex64
    np.testing.assert_allclose(state.psi, np.fft.ifft(spectral, axis=-1), atol=1e-9)
    assert state.psi.dtype == np.complex64
    state.psi = np.ones(state.psi.shape, dtype=np.float64)
    assert state.psi.dtype == np.complex64
    assert state.psi_k is None
    state.psi_k = np.zeros(state.psi.shape, dtype=np.float64)
    assert state.psi_k.dtype == np.complex64
    np.testing.assert_array_equal(state.psi, np.ones_like(state.psi))
    with pytest.raises(ValueError, match="batch_size"):
        SimulationState(mesh, batch_size=0)


def test_state_deterministic_field_targets_positive_spin():
    mesh = grid()
    initial = InitialConditionParameters(type="plane-wave", amplitude=1.5, kx=0)
    state = SimulationState(mesh, mode="none", components=2, batch_size=2,
                            initial_condition=initial)
    np.testing.assert_array_equal(state.psi[:, 0], np.full_like(state.psi[:, 0], 1.5))
    np.testing.assert_array_equal(state.psi[:, 1], np.zeros_like(state.psi[:, 1]))


def test_drive_rotating_frame_sign():
    mesh = grid()
    constants = PhysicsConstants(hbar=0.7)
    drive = CoherentDrive(spatial=np.full(mesh.shape, 0.4), envelope=lambda t: 2,
                          energy=0.3)
    field = np.full((1, 1, mesh.nx), 1 + 2j)
    result = model(mesh, physics=constants, drive=drive).drive_contribution(field, 0.2)
    np.testing.assert_allclose(result, 1j * 0.3 * field / 0.7 - 1j * 0.8 / 0.7)


def test_periodic_te_tm_both_components_unequal_spacing():
    mesh = grid(ndim=2, nx=12, ny=10, lx=8, ly=11)
    beta = 0.17
    constants = PhysicsConstants(spin="spinor", te_tm=beta, hbar=0.9)
    phase = np.exp(1j * (2 * np.pi * 2 * np.arange(mesh.nx)[None, :] / mesh.nx
                            + 2 * np.pi * np.arange(mesh.ny)[:, None] / mesh.ny))
    field = np.stack((phase, (0.7 - 0.3j) * phase), axis=0)[None]
    energy = model(mesh, physics=constants)._te_tm_energy(field)
    kx = 2 * np.pi * 2 / mesh.lx
    ky = 2 * np.pi / mesh.ly
    dxx = -4 * np.sin(kx * mesh.dx / 2) ** 2 / mesh.dx ** 2
    dyy = -4 * np.sin(ky * mesh.dy / 2) ** 2 / mesh.dy ** 2
    dxy = -np.sin(kx * mesh.dx) * np.sin(ky * mesh.dy) / (mesh.dx * mesh.dy)
    np.testing.assert_allclose(energy[:, 0], -beta * (dxx - dyy - 2j * dxy) * field[:, 1], atol=1e-14)
    np.testing.assert_allclose(energy[:, 1], -beta * (dxx - dyy + 2j * dxy) * field[:, 0], atol=1e-14)


def test_closed_te_tm_edges_and_corners_unequal_spacing():
    mesh = grid(ndim=2, boundary="closed-interval", nx=7, ny=6, lx=8, ly=11)
    constants = PhysicsConstants(spin="spinor", te_tm=0.3)
    source = mesh.X ** 2 + 0.7 * mesh.Y ** 2 + 0.2 * mesh.X * mesh.Y
    field = np.stack((source, 2 * source), axis=0)[None].astype(np.complex128)
    padded = np.pad(field[:, ::-1], ((0, 0), (0, 0), (1, 1), (1, 1)), mode="reflect")
    dxx = (padded[..., 1:-1, 2:] - 2 * field[:, ::-1] + padded[..., 1:-1, :-2]) / mesh.dx ** 2
    dyy = (padded[..., 2:, 1:-1] - 2 * field[:, ::-1] + padded[..., :-2, 1:-1]) / mesh.dy ** 2
    dxy = (padded[..., 2:, 2:] - padded[..., 2:, :-2]
           - padded[..., :-2, 2:] + padded[..., :-2, :-2]) / (4 * mesh.dx * mesh.dy)
    expected = -0.3 * (dxx - dyy + np.stack((-2j * dxy[:, 0], 2j * dxy[:, 1]), axis=1))
    actual = model(mesh, physics=constants)._te_tm_energy(field)
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    np.testing.assert_allclose(dxy[..., 0, 0], 0)


@pytest.mark.parametrize("boundary,ndim,nx,ny", [
    ("periodic", 1, 5, 0), ("closed-interval", 1, 2, 0),
    ("closed-interval", 1, 5, 0), ("periodic", 2, 4, 5),
    ("closed-interval", 2, 2, 2), ("closed-interval", 2, 4, 5),
])
def test_model_laplacian_matches_reservoir_stencil(boundary, ndim, nx, ny):
    mesh = grid(ndim=ndim, boundary=boundary, nx=nx, ny=ny)
    random = np.random.default_rng(16)
    field = random.normal(size=(1, 1, *mesh.shape)) + 1j * random.normal(size=(1, 1, *mesh.shape))
    out = np.empty_like(field)
    model(mesh)._laplacian(field, out)
    expected = real_laplacian(field, np, mesh.dx, mesh.dy if ndim == 2 else None, boundary)
    np.testing.assert_allclose(out, expected, atol=1e-14)


def test_spinor_kinetic_relaxation_and_scalar_inactive_shift():
    mesh = grid()
    phase = np.exp(2j * np.pi * np.arange(mesh.nx) / mesh.nx)
    spinor = np.stack((phase, 2 * phase), axis=0)[None]
    constants = PhysicsConstants(spin="spinor", hbar=0.8, m_eff=0.4,
                                 kinetic_relaxation_eta=0.3, gamma_C=0,
                                 g_C=0, g_R=0, g_I=0, R=0, te_tm=0)
    shared = model(mesh, physics=constants, reservoir=FixedReservoir(0.7))
    derivative, _ = shared.rhs(spinor, (), 0)
    k2 = 4 * np.sin(np.pi / mesh.nx) ** 2 / mesh.dx ** 2
    expected = (-1j * 0.8 * k2 / (2 * 0.4) - 0.3 * 0.7 * 0.8 * k2 / (2 * 0.4)) * spinor
    np.testing.assert_allclose(derivative, expected, atol=1e-14)
    separate = model(mesh, physics=constants,
                     reservoir=FixedReservoir(np.array([[[0.7], [1.1]]])),
                     reservoir_components=2, pump_weights=np.ones((1, 2, 1)))
    derivative, _ = separate.rhs(spinor, (), 0)
    expected = (-1j * 0.8 * k2 / (2 * 0.4)
                - 0.3 * separate.reservoir.active * 0.8 * k2 / (2 * 0.4)) * spinor
    np.testing.assert_allclose(derivative, expected, atol=1e-14)
    scalar_constants = PhysicsConstants(g_C=0, g_R=0, g_I=0.6, gamma_C=0, R=0)
    scalar = np.ones((1, 1, mesh.nx), dtype=np.complex128)
    derivative, _ = model(mesh, physics=scalar_constants,
                          reservoir=FixedReservoir(0, 0.5)).rhs(scalar, (), 0)
    np.testing.assert_allclose(derivative, -1j * 0.6 * 0.5 / scalar_constants.hbar)


@pytest.mark.parametrize("channels", [1, 2])
def test_spinor_shared_and_separate_reservoir_depletion(channels):
    mesh = grid()
    constants = PhysicsConstants(spin="spinor", gamma_R=0.1, R=0.2)
    reservoir = SingleReservoir(ReservoirParameters(components=channels), constants, mesh)
    density = np.full((1, channels, mesh.nx), 0.8)
    field = np.stack((np.ones(mesh.nx), 2 * np.ones(mesh.nx)), axis=0)[None].astype(np.complex128)
    weights = np.array([[[0.25], [0.75]]]) if channels == 2 else None
    subject = model(mesh, physics=constants, reservoir=reservoir,
                    reservoir_components=channels, pump_weights=weights)
    subject.pump = lambda t: 1.2
    _, (derivative,) = subject.rhs(field, (density,), 0)
    if channels == 1:
        expected = 1.2 - (0.1 + 0.2 * (1 + 4)) * density
    else:
        expected = 1.2 * weights - (0.1 + 0.2 * np.array([[[1], [4]]])) * density
    np.testing.assert_allclose(derivative, expected)


@pytest.mark.parametrize("ndim", [1, 2])
def test_scalar_rhs_combines_local_terms_and_drive(ndim):
    mesh = grid(ndim=ndim)
    constants = PhysicsConstants(hbar=0.8, m_eff=0.4, g_C=0.2, g_R=0.3,
                                 g_I=0.4, R=0.5, gamma_C=0.6,
                                 kinetic_relaxation_eta=0.7)
    field = np.arange(np.prod(mesh.shape), dtype=float).reshape((1, 1, *mesh.shape))
    field = (1 + field / 10 + 0.2j).astype(np.complex128)
    active, inactive = 0.3, 0.4
    drive = CoherentDrive(spatial=np.full(mesh.shape, 0.25),
                          envelope=lambda t: 2, energy=0.15)

    class Energy(Term):
        category = "energy"

        def coefficient(self, field, reservoir, reservoir_fields, t):
            return 0.35

    class Rate(Term):
        category = "rate"

        def coefficient(self, field, reservoir, reservoir_fields, t):
            return -0.12

    potential = np.full(mesh.shape, 0.1)
    subject = model(mesh, physics=constants, reservoir=FixedReservoir(active, inactive),
                    drive=drive, terms=(Energy({}, mesh, None), Rate({}, mesh, None)))
    subject.potential = potential
    actual, derivatives = subject.rhs(field, (), 0.4)
    lap = (np.roll(field, -1, axis=-1) - 2 * field
           + np.roll(field, 1, axis=-1)) / mesh.dx ** 2
    if ndim == 2:
        lap = lap + (np.roll(field, -1, axis=-2) - 2 * field
                     + np.roll(field, 1, axis=-2)) / mesh.dy ** 2
    energy = (-constants.hbar ** 2 * lap / (2 * constants.m_eff)
              + (0.1 + 0.2 * abs(field) ** 2 + 0.3 * active
                 + 0.4 * inactive + 0.35) * field)
    expected = (-1j * energy / constants.hbar
                + ((0.5 * active - 0.6) / 2 - 0.12) * field
                + 0.7 * active * constants.hbar * lap / (2 * constants.m_eff)
                + 1j * 0.15 * field / constants.hbar
                - 1j * 0.5 / constants.hbar)
    assert derivatives == ()
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    np.testing.assert_allclose(subject.extra_population_noise_rate(field, (), 0.4),
                               np.full(field.shape, 0.24))


def test_term_category_and_cuda_layout():
    class MissingCategory(Term):
        def coefficient(self, field, reservoir, reservoir_fields, t):
            return 0

    with pytest.raises(ValueError, match="category"):
        MissingCategory({}, None, None)
    assert CudaSnippet("x", (("double*", "x", "raw"),)).arguments[0][2] == "raw"
    with pytest.raises(ValueError, match="layout"):
        CudaSnippet("x", (("double*", "x", "unknown"),))
