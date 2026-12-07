"""Independent analytic checks for coupled field and reservoir dynamics."""

from __future__ import annotations

import numpy as np
import pytest

from polarism.compute_engine import compute_engine
from polarism.simulation_controller import SimulationController
from tests.unit.conftest import small_config


@pytest.mark.compliance
def test_coupled_uniform_single_reservoir_fixed_point() -> None:
    """Check both rates at the algebraic fixed point and convergence to it."""
    compute_engine.xp = np
    cfg = small_config(
        physics__gamma_C=0.1,
        physics__gamma_R=0.05,
        physics__R=0.2,
        physics__g_C=0.0,
        physics__g_R=0.0,
        laser__P0=0.0,
        solver__dt=0.05,
        solver__total_time=200.0,
    )
    controller = SimulationController(cfg)
    pump = np.full(controller.grid.shape, 0.1)
    controller.model.pump = lambda t: pump
    fixed_n = 0.1 / 0.2
    fixed_rho = 0.1 / 0.1 - 0.05 / 0.2
    field = np.full_like(controller.state.field, np.sqrt(fixed_rho))
    reservoir = (np.full_like(controller.reservoir.nR, fixed_n),)
    dfield, (dn,) = controller.model.rhs(field, reservoir, 0.0)
    np.testing.assert_allclose(dfield, 0.0, atol=1e-14)
    np.testing.assert_allclose(dn, 0.0, atol=1e-14)

    controller.state.psi.fill(np.sqrt(0.3))
    controller.reservoir.nR.fill(0.2)
    for _ in range(4000):
        controller.solver.step(controller.model, controller.state, cfg.solver.dt)
    np.testing.assert_allclose(np.abs(controller.state.psi) ** 2, fixed_rho, rtol=3e-3)
    np.testing.assert_allclose(controller.reservoir.nR, fixed_n, rtol=3e-3)


@pytest.mark.compliance
def test_uniform_active_inactive_and_opposite_spin_phase_rate() -> None:
    """Pin the signs of three independent energy shifts in a uniform spinor."""
    compute_engine.xp = np
    cfg = small_config(
        physics__spin="spinor",
        physics__g_C=0.0,
        physics__g_R=0.17,
        physics__g_I=0.09,
        physics__alpha_2=-0.13,
        physics__R=0.0,
        physics__gamma_C=0.0,
        reservoir__reservoir_type="double",
        laser__P0=0.0,
    )
    controller = SimulationController(cfg)
    field = np.empty_like(controller.state.field)
    field[:, 0] = np.sqrt(0.7)
    field[:, 1] = np.sqrt(0.4)
    active = np.full_like(controller.reservoir.nA, 0.6)
    inactive = np.full_like(controller.reservoir.nI, 0.25)
    dfield, _ = controller.model.rhs(field, (active, inactive), 0.0)
    common = 0.17 * 0.6 + 0.09 * 0.25
    expected = np.array([common - 0.13 * 0.4, common - 0.13 * 0.7])
    measured = np.imag((dfield / field)[0, :, 0, 0])
    np.testing.assert_allclose(measured, -expected / cfg.physics.hbar, rtol=1e-12)
    np.testing.assert_allclose(np.real(dfield / field), 0.0, atol=1e-14)


@pytest.mark.compliance
def test_plane_wave_kinetic_relaxation_decay() -> None:
    """Compare a periodic plane wave with its discrete kinetic eigenvalue."""
    compute_engine.xp = np
    cfg = small_config(
        grid__ndim=1,
        grid__nx=64,
        grid__lx=32.0,
        physics__kinetic_relaxation_eta=0.37,
        physics__gamma_C=0.0,
        physics__gamma_R=0.0,
        physics__R=0.0,
        physics__g_C=0.0,
        physics__g_R=0.0,
        laser__P0=0.0,
        solver__dt=0.001,
    )
    controller = SimulationController(cfg)
    mode = 3
    phase = 2 * np.pi * mode * np.arange(cfg.grid.nx) / cfg.grid.nx
    controller.state.field[:] = np.exp(1j * phase)
    controller.reservoir.nR.fill(0.8)
    controller.model.pump = lambda t: np.zeros(controller.grid.shape)
    initial = controller.state.field.copy()
    for _ in range(100):
        controller.solver.step(controller.model, controller.state, cfg.solver.dt)
    discrete_k2 = 4 * np.sin(np.pi * mode / cfg.grid.nx) ** 2 / controller.grid.dx**2
    decay = np.exp(-0.37 * 0.8 * cfg.physics.hbar * discrete_k2 * 0.1 / (2 * cfg.physics.m_eff))
    np.testing.assert_allclose(np.abs(controller.state.field / initial), decay, rtol=1e-7)
