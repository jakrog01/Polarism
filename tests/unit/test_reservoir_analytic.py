"""Analytic transient checks for reservoir updates and diffusion."""

from __future__ import annotations

import numpy as np
import pytest

from polarism.compute_engine import compute_engine
from polarism.config.simulation_parameters import PhysicsConstants, ReservoirParameters
from polarism.reservoir.double_reservoir import DoubleReservoir
from polarism.reservoir.quadratic_double_reservoir import QuadraticDoubleReservoir
from polarism.reservoir.single_reservoir import SingleReservoir
from tests.unit.conftest import grid


@pytest.mark.parametrize("kind", [SingleReservoir, DoubleReservoir, QuadraticDoubleReservoir])
def test_step_matches_finite_linear_decay(kind) -> None:
    """Require a measurable midpoint step for each reservoir implementation."""
    compute_engine.xp = np
    physics = PhysicsConstants(
        gamma_R=0.4, gamma_A=0.3, gamma_I=0.2,
        R=0.0, R_IA=0.0, R_AI=0.0, kappa=0.0,
    )
    reservoir = kind(ReservoirParameters(expose_results=False), physics, grid(8, 8))
    initial = tuple(np.full_like(component, 2.0 + index)
                    for index, component in enumerate(reservoir.get_state()))
    reservoir.set_state(initial)
    reservoir.step(0.2, np.zeros((1, 1, 8, 8), complex), np.zeros((8, 8)))
    rates = (physics.gamma_R,) if kind is SingleReservoir else (
        (physics.gamma_A, physics.gamma_I) if kind is DoubleReservoir
        else (physics.gamma_R, physics.gamma_I)
    )
    for actual, start, rate in zip(reservoir.get_state(), initial, rates):
        expected = start * np.exp(-rate * 0.2)
        assert np.max(np.abs(actual - start)) > 0.05
        np.testing.assert_allclose(actual, expected, rtol=3e-4)


@pytest.mark.compliance
def test_periodic_reservoir_fourier_mode_diffusion() -> None:
    """Compare a Fourier amplitude with exponential diffusion decay."""
    compute_engine.xp = np
    spatial_grid = grid(64, 8)
    diffusion = 0.31
    reservoir = SingleReservoir(
        ReservoirParameters(expose_results=False),
        PhysicsConstants(gamma_R=0.0, R=0.0, reservoir_diffusion_R=diffusion),
        spatial_grid,
    )
    mode = 4
    cosine = np.cos(2 * np.pi * mode * np.arange(64) / 64)
    initial = 1.5 + 0.4 * cosine[None, None, None, :]
    reservoir.set_state((np.broadcast_to(initial, (1, 1, 8, 64)).copy(),))
    zero_psi = np.zeros((1, 1, 8, 64), complex)
    pump = np.zeros((8, 64))
    dt = 0.005
    for _ in range(100):
        reservoir.step(dt, zero_psi, pump)
    discrete_k2 = 4 * np.sin(np.pi * mode / 64) ** 2 / spatial_grid.dx**2
    expected = 1.5 + 0.4 * np.exp(-diffusion * discrete_k2 * 0.5) * cosine
    np.testing.assert_allclose(
        reservoir.nR[0, 0], np.broadcast_to(expected, (8, 64)), rtol=1e-6,
    )
