"""Interaction-picture RK4 solver."""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Union

from polarism.config.dtype_utils import complex_dtype, real_dtype
from polarism.dispersion import apply_spinor_matrix, spinor_matrix_exponential
from polarism.laser.pump_field import evaluate_pump
from polarism.simulation_state import SimulationState
from polarism.solver.abstract_solver import AbstractSolver, ACCEPTED, SolverCapabilities
from polarism.solver.solver_registry import register_solver

if TYPE_CHECKING:
    import cupy as cp
    import numpy as np

    from polarism.boundary_conditions.boundary_condition import BoundaryCondition
    from polarism.config.simulation_parameters import Config
    from polarism.grid.simulation_grid import SimulationGrid
    from polarism.reservoir.abstract_reservoir import AbstractReservoir


@register_solver("ip-rk4")
class IPRK4Solver(AbstractSolver):
    """Integrate periodic fields with fourth-order interaction-picture RK4.

    FFTs apply the linear dispersion exactly between four coupled nonlinear
    field and reservoir stages. Time order is four; space uses spectral
    differentiation on 1D or 2D periodic grids. Scalar and spinor fields,
    built-in and quantitative plugin reservoirs are supported. Each step
    advances field, reservoir state, time and tick.
    """
    capabilities = SolverCapabilities(
        components=frozenset({1, 2}), ndim=frozenset({1, 2}),
        grid_types=frozenset({"periodic"}), reservoirs=frozenset({"single", "double", "quadratic-double", "none"}),
        custom_reservoirs="quantitative", potential=True,
        kinetic_relaxation=True, dispersion=frozenset({"*"}),
        coherent_drive=True, time_dependent_potential=True,
        noise=frozenset({"none", "wigner"}),
        quantitative_reservoirs=frozenset({"single", "double", "quadratic-double", "none"}),
        description="Interaction-picture RK4. Stage-coupled reservoir. FFT-only, periodic grid only. Evaluates kinetic_relaxation_eta spectrally via _forward/_inverse. For GPU-native spectral production use 'ifrk4-fft-cuda'.",
    )
    def __init__(self, config: Config, grid: SimulationGrid, model):
        """Precompute the interaction-picture spectral propagators.

        Propagators are stored at the configured solver precision, including
        float32 for single-precision runs.

        Parameters
        ----------
        config : Config
            Solver settings, including step size in ps and precision.
        grid : SimulationGrid
            Periodic grid with spectral wavenumbers in inverse µm.
        model : Model
            Physical model supplying dispersion and field components.
        """
        super().__init__(config, grid, model)
        self._has_drive = model.drive is not None
        self._time_dependent_potential = model.time_dependent_potential
        self._fft = self.xp.fft.fft if grid.ndim == 1 else self.xp.fft.fft2
        self._ifft = self.xp.fft.ifft if grid.ndim == 1 else self.xp.fft.ifft2
        dt = self.config.solver.dt
        hbar = self.batch_physics.get("hbar")
        m_eff = self.batch_physics.get("m_eff")

        self._eta = self.batch_physics.get("kinetic_relaxation_eta")

        self._spinor = model.components == 2
        if self._spinor:
            matrix = model.dispersion.matrix(grid, self.batch_physics, 2)
            cdtype = complex_dtype(self.xp, getattr(config.solver, "precision", "double"))
            self._exp_L_half = spinor_matrix_exponential(matrix, hbar, dt / 2, self.xp).astype(cdtype)
            self._exp_L_full = spinor_matrix_exponential(matrix, hbar, dt, self.xp).astype(cdtype)
            self._exp_L_neg_half = spinor_matrix_exponential(matrix, hbar, -dt / 2, self.xp).astype(cdtype)
            self._exp_L_neg_full = spinor_matrix_exponential(matrix, hbar, -dt, self.xp).astype(cdtype)
            self._L_eig = grid.k_squared.astype(real_dtype(self.xp, getattr(config.solver, "precision", "double")))
            self._hbar_over_2m = hbar / (2.0 * m_eff)
            return

        precision = getattr(config.solver, "precision", "double")
        cdtype = complex_dtype(self.xp, precision)
        self._L_eig = grid.k_squared.astype(real_dtype(self.xp, precision))
        if model.dispersion.kind == "parabolic":
            self._L = -1j * hbar * grid.k_squared / (2 * m_eff)
        else:
            self._L = -1j * model.dispersion.energy(grid, self.batch_physics) / hbar


        self._exp_L_half = self.xp.exp(self._L * (dt / 2)).astype(cdtype)
        self._exp_L_full = self.xp.exp(self._L * dt).astype(cdtype)
        self._exp_L_neg_half = self.xp.exp(-self._L * (dt / 2)).astype(cdtype)
        self._exp_L_neg_full = self.xp.exp(-self._L * dt).astype(cdtype)
        self._hbar_over_2m = hbar / (2.0 * m_eff)

    def _forward(self, psi):
        """Transform psi to spectral space."""
        return self._fft(psi)

    def _inverse(self, psi_k):
        """Transform from spectral space back to real space."""
        return self._ifft(psi_k)

    def _linear(self, propagator, field):
        """Apply the spinor spectral propagator."""
        return apply_spinor_matrix(propagator, field, self.xp)

    def _reservoir_derivatives(self, model, field, pump, state):
        """Evaluate component or shared reservoir rates."""
        if model.reservoir_components == 2:
            return model.reservoir.get_derivatives(field, pump * model.pump_weights, state)
        density = (field.real * field.real + field.imag * field.imag).sum(axis=1, keepdims=True)
        return model.reservoir.get_derivatives(field[:, :1], pump, state, rho=density)

    def _nonlinear_rhs(self, psi, nR, nI, potential, psi_k=None):
        """Compute the nonlinear right-hand side."""
        hbar = self.batch_physics.get("hbar")
        g_C = self.batch_physics.get("g_C")
        g_R = self.batch_physics.get("g_R")
        g_I = self.batch_physics.get("g_I")
        R = self.batch_physics.get("R")
        gamma_C = self.batch_physics.get("gamma_C")

        rho = self.xp.abs(psi) ** 2
        eff_energy = potential + g_C * rho + g_R * nR + g_I * nI
        if self._spinor:
            eff_energy = eff_energy + self.batch_physics.get("alpha_2") * rho[:, ::-1]
        gain_loss = (R * nR - gamma_C) / 2.0
        rhs = (-1j / hbar) * eff_energy * psi + gain_loss * psi

        if self.batch_physics.any_nonzero("kinetic_relaxation_eta"):
            if psi_k is None:
                psi_k = self._forward(psi)
            lap_psi = self._inverse(-self._L_eig * psi_k)
            rhs = rhs + self._eta * nR * self._hbar_over_2m * lap_psi

        return rhs

    def step(self, model, state, dt=None):
        """Advance the interaction-picture field and reservoir through RK4.

        The configured interval is used. Spectral kinetic evolution is exact
        per stage, while nonlinear and reservoir terms are fourth order in
        time; the field, reservoir, time and tick advance together.

        Parameters
        ----------
        model : Model
            Dispersion, pump, potential, reservoir and nonlinear terms.
        state : SimulationState
            Mutable field ``(batch, component, *space)`` and time in ps.
        dt : float, optional
            Must be None or the configured interval in ps.

        Returns
        -------
        StepReport
            Accepted fixed-step report.
        """
        dt = self.fixed_step_dt(dt)
        potential = model.potential
        pump = model.pump
        reservoir = model.reservoir
        boundary_condition = model.boundary
        self.batch_physics.check(state.field, getattr(state, "components", 1))
        t = state.t
        p0 = evaluate_pump(pump, t)
        p_half = evaluate_pump(pump, t + 0.5 * dt)
        p1 = evaluate_pump(pump, t + dt)

        psi0 = state.field
        res0 = reservoir.get_state()

        psi0_k = self._forward(psi0)
        nR_0 = reservoir.get_active_density(res0)
        nI_0 = reservoir.get_inactive_density(res0)
        if self._time_dependent_potential:
            potential = model.potential_at(t)
        N1 = self._nonlinear_rhs(psi0, nR_0, nI_0, potential, psi0_k)
        if model.terms:
            N1 = N1 + model.extra_rhs(psi0, res0, t)
        if self._has_drive:
            N1 = N1 + model.drive_contribution(psi0, t)
        N1_k = self._forward(N1)
        k1_u = N1_k
        k1_res = self._reservoir_derivatives(model, psi0, p0, res0) if self._spinor else reservoir.get_derivatives(psi0, p0, res0)

        u_mid = psi0_k + (dt / 2) * k1_u
        psi_mid_k = self._linear(self._exp_L_half, u_mid) if self._spinor else self._exp_L_half * u_mid
        psi_mid = self._inverse(psi_mid_k)
        res_mid = tuple(r + 0.5 * dt * k for r, k in zip(res0, k1_res))
        nR_mid = reservoir.get_active_density(res_mid)
        nI_mid = reservoir.get_inactive_density(res_mid)
        if self._time_dependent_potential:
            potential = model.potential_at(t + 0.5 * dt)
        N2 = self._nonlinear_rhs(psi_mid, nR_mid, nI_mid, potential, psi_mid_k)
        if model.terms:
            N2 = N2 + model.extra_rhs(psi_mid, res_mid, t + 0.5 * dt)
        if self._has_drive:
            N2 = N2 + model.drive_contribution(psi_mid, t + 0.5 * dt)
        N2_k = self._forward(N2)
        k2_u = self._linear(self._exp_L_neg_half, N2_k) if self._spinor else self._exp_L_neg_half * N2_k
        k2_res = self._reservoir_derivatives(model, psi_mid, p_half, res_mid) if self._spinor else reservoir.get_derivatives(psi_mid, p_half, res_mid)

        u_mid2 = psi0_k + (dt / 2) * k2_u
        psi_mid2_k = self._linear(self._exp_L_half, u_mid2) if self._spinor else self._exp_L_half * u_mid2
        psi_mid2 = self._inverse(psi_mid2_k)
        res_mid2 = tuple(r + 0.5 * dt * k for r, k in zip(res0, k2_res))
        nR_mid2 = reservoir.get_active_density(res_mid2)
        nI_mid2 = reservoir.get_inactive_density(res_mid2)
        if self._time_dependent_potential:
            potential = model.potential_at(t + 0.5 * dt)
        N3 = self._nonlinear_rhs(psi_mid2, nR_mid2, nI_mid2, potential, psi_mid2_k)
        if model.terms:
            N3 = N3 + model.extra_rhs(psi_mid2, res_mid2, t + 0.5 * dt)
        if self._has_drive:
            N3 = N3 + model.drive_contribution(psi_mid2, t + 0.5 * dt)
        N3_k = self._forward(N3)
        k3_u = self._linear(self._exp_L_neg_half, N3_k) if self._spinor else self._exp_L_neg_half * N3_k
        k3_res = self._reservoir_derivatives(model, psi_mid2, p_half, res_mid2) if self._spinor else reservoir.get_derivatives(psi_mid2, p_half, res_mid2)

        u_end = psi0_k + dt * k3_u
        psi_end_k = self._linear(self._exp_L_full, u_end) if self._spinor else self._exp_L_full * u_end
        psi_end = self._inverse(psi_end_k)
        res_end = tuple(r + dt * k for r, k in zip(res0, k3_res))
        nR_end = reservoir.get_active_density(res_end)
        nI_end = reservoir.get_inactive_density(res_end)
        if self._time_dependent_potential:
            potential = model.potential_at(t + dt)
        N4 = self._nonlinear_rhs(psi_end, nR_end, nI_end, potential, psi_end_k)
        if model.terms:
            N4 = N4 + model.extra_rhs(psi_end, res_end, t + dt)
        if self._has_drive:
            N4 = N4 + model.drive_contribution(psi_end, t + dt)
        N4_k = self._forward(N4)
        k4_u = self._linear(self._exp_L_neg_full, N4_k) if self._spinor else self._exp_L_neg_full * N4_k
        k4_res = self._reservoir_derivatives(model, psi_end, p1, res_end) if self._spinor else reservoir.get_derivatives(psi_end, p1, res_end)

        u_new = psi0_k + (dt / 6.0) * (k1_u + 2 * k2_u + 2 * k3_u + k4_u)
        psi_new_k = self._linear(self._exp_L_full, u_new) if self._spinor else self._exp_L_full * u_new
        state.field = self._inverse(psi_new_k)

        state.field = boundary_condition.after_step_action(state.field)

        res_new = tuple(
            r0 + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            for r0, k1, k2, k3, k4 in zip(res0, k1_res, k2_res, k3_res, k4_res)
        )
        reservoir.set_state(tuple(self.xp.maximum(x, 0) for x in res_new))
        state.step += 1
        state.t = state.t0 + state.step * dt
        return ACCEPTED
