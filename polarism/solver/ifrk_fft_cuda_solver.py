"""Lawson integrating-factor Runge-Kutta solver."""
from __future__ import annotations

from typing import TYPE_CHECKING
from dataclasses import replace

import numpy as np

from polarism.config.dtype_utils import complex_dtype, real_dtype
from polarism.dispersion import apply_spinor_matrix, spinor_matrix_exponential
from polarism.laser.pump_field import evaluate_pump
from polarism.simulation_state import SimulationState
from polarism.solver.abstract_solver import AbstractSolver, ACCEPTED, SolverCapabilities, StepReport
from polarism.solver.solver_registry import register_solver
from polarism.solver.tableaus import TABLEAUS

if TYPE_CHECKING:
    from polarism.boundary_conditions.boundary_condition import BoundaryCondition
    from polarism.config.simulation_parameters import Config
    from polarism.grid.simulation_grid import SimulationGrid
    from polarism.reservoir.abstract_reservoir import AbstractReservoir


@register_solver("ifrk-fft-cuda")
class IFRKFFTCudaSolver(AbstractSolver):
    """Integrate field and reservoir with stage-coupled spectral Lawson RK.

    The selected explicit tableau sets time order, while FFT differentiation
    is spectral on 1D or 2D periodic grids. Scalar and spinor fields and
    built-in or quantitative plugin reservoirs are supported. The generic
    path also supports CPU; a fused CuPy path handles eligible reservoirs.
    Accepted steps advance field, reservoir, time and tick.

    The generic fixed-step spinor path caches up to one
    ``(M, 2, 2, *S)`` complex array per distinct ``(fraction, h)`` tableau
    pair, including up to 68 arrays for ``vern9``. Adaptive mode does not
    retain these phases.
    """
    capabilities = SolverCapabilities(
        components=frozenset({1, 2}), ndim=frozenset({1, 2}),
        grid_types=frozenset({"periodic"}), reservoirs=frozenset({"single", "double", "quadratic-double", "none"}),
        custom_reservoirs="quantitative", potential=True,
        kinetic_relaxation=True, dispersion=frozenset({"parabolic"}), terms=True,
        coherent_drive=True, time_dependent_potential=True,
        noise=frozenset({"none", "wigner"}),
        adaptive=True, k_projection=True,
        cuda=True,
        quantitative_reservoirs=frozenset({"single", "double", "quadratic-double", "none"}),
        description='FFT interaction-picture RK solver with selectable tableau. Stage-coupled reservoir and cuFFT fused stages for supported GPU cases. Evaluates kinetic_relaxation_eta in nonlinear RHS. Spectral production path for periodic grids; use a wide CAP absorber for open boundaries.',
    )

    def __init__(self, config: Config, grid: SimulationGrid, model) -> None:
        """Prepare Fourier operators, tableau and optional CUDA stage data.

        Parameters
        ----------
        config : Config
            Solver tableau, precision and configured interval in ps.
        grid : SimulationGrid
            Periodic 1D or 2D FFT grid with wavevectors in 1/um.
        model : Model
            Dispersion, component count and batched physics.

        Raises
        ------
        ValueError
            If the grid boundary is not periodic.
        """
        super().__init__(config, grid, model)
        self._model_features = model
        self._ndim = grid.ndim
        self._fft = self.xp.fft.fft if grid.ndim == 1 else self.xp.fft.fft2
        self._ifft = self.xp.fft.ifft if grid.ndim == 1 else self.xp.fft.ifft2
        if grid.boundary != "periodic":
            raise ValueError(
                f"{config.solver.method} requires grid_type='periodic', got '{grid.boundary}'. "
                "For open boundaries use a wide CAP absorber on a periodic grid."
            )
        self.tableau = TABLEAUS[getattr(self, "tableau_name", config.solver.tableau)]
        self._precision = config.solver.precision
        self._real_dtype = real_dtype(self.xp, self._precision)
        self._complex_dtype = complex_dtype(self.xp, self._precision)
        self._scalar = np.float32 if self._precision == "single" else np.float64
        self._k_squared = self.xp.asarray(grid.k_squared, dtype=self._real_dtype)
        self._minus_k_squared = -self._k_squared
        self.k_mask = None
        if config.solver.k_max_um is not None:
            self.k_mask = self.xp.sqrt(grid.k_squared) <= config.solver.k_max_um
            for noise in (model.noise, model.extra_noise):
                if noise is not None:
                    noise.k_mask = self.k_mask
        self._spinor = model.components == 2
        self._spinor_matrix_kernel = None
        if self._spinor:
            self._spinor_matrix = model.dispersion.matrix(grid, self.batch_physics, 2)
            self._spinor_phase_cache = {}
            if getattr(self.xp, "__name__", "") == "cupy":
                from polarism.solver.split_step_fft_cuda_solver import spinor_matrix_kernel_source

                self._spinor_matrix_kernel = self.xp.RawKernel(
                    spinor_matrix_kernel_source(config.solver.precision), "spinor_matrix_product")
        phase_rate = -self.batch_physics.get("hbar") / (2.0 * self.batch_physics.get("m_eff"))
        self._phase_rate = (self._scalar(phase_rate) if self.batch_physics.size is None
                            else self.xp.asarray(phase_rate, dtype=self._real_dtype))
        self._hbar = self.batch_physics.get("hbar")
        self._hbar_over_2m = self.batch_physics.get("hbar") / (2.0 * self.batch_physics.get("m_eff"))
        self._g_C = self.batch_physics.get("g_C")
        self._g_R = self.batch_physics.get("g_R")
        self._g_I = self.batch_physics.get("g_I")
        self._R = self.batch_physics.get("R")
        self._gamma_C = self.batch_physics.get("gamma_C")
        self._eta = self.batch_physics.get("kinetic_relaxation_eta")
        self._a = tuple(tuple(float(v) for v in row) for row in self.tableau.A)
        self._b = tuple(float(v) for v in self.tableau.b)
        self._c = tuple(float(v) for v in self.tableau.c)
        self._grid = grid
        self._fused = None

    def _cuda(self, reservoir):
        if self.config.solver.adaptive:
            return None
        if getattr(self.xp, "__name__", "") != "cupy":
            return None
        if any(term.cuda is None for term in self._model_features.terms):
            return None
        if self._fused is None:
            from polarism.solver.ifrk_cuda_fused import FusedIFRK
            self._fused = FusedIFRK(self, self._grid)
        return self._fused if self._fused.eligible(reservoir) else None

    def _phase(self, fraction: float, h: float):
        if self._spinor:
            if self.config.solver.adaptive:
                return spinor_matrix_exponential(
                    self._spinor_matrix, self._hbar, h * fraction, self.xp
                ).astype(self._complex_dtype)
            key = (fraction, h)
            if key not in self._spinor_phase_cache:
                self._spinor_phase_cache[key] = spinor_matrix_exponential(
                    self._spinor_matrix, self._hbar, h * fraction, self.xp
                ).astype(self._complex_dtype)
            return self._spinor_phase_cache[key]
        angle = self._phase_rate * self._scalar(h * fraction) * self._k_squared
        phase = self.xp.exp(1j * angle).astype(self._complex_dtype, copy=False)
        if self.k_mask is not None:
            phase *= self.k_mask
        return phase

    def _linear(self, fraction, h, field):
        phase = self._phase(fraction, h)
        if self._spinor_matrix_kernel is not None:
            from polarism.solver.split_step_fft_cuda_solver import apply_spinor_matrix_cuda

            return apply_spinor_matrix_cuda(self._spinor_matrix_kernel, phase, field, self.xp)
        return apply_spinor_matrix(phase, field, self.xp) if self._spinor else phase * field

    def _reservoir_derivatives(self, model, field, pump, res_state, rho):
        if not self._spinor:
            return model.reservoir.get_derivatives(field, pump, res_state, rho)
        if model.reservoir_components == 2:
            return model.reservoir.get_derivatives(
                field, pump * model.pump_weights, res_state, rho)
        shared = rho.sum(axis=1, keepdims=True)
        return model.reservoir.get_derivatives(field[:, :1], pump, res_state, shared)

    def _rhs_psi(self, psi, res_state, potential, reservoir, rho=None, psi_k=None):
        n_active = reservoir.get_active_density(res_state)
        n_inactive = reservoir.get_inactive_density(res_state)
        density = rho if rho is not None else psi.real * psi.real + psi.imag * psi.imag
        eff_energy = potential + self._g_C * density + self._g_R * n_active + self._g_I * n_inactive
        if self._spinor:
            eff_energy = eff_energy + self.batch_physics.get("alpha_2") * density[:, ::-1]
        gain_loss = 0.5 * (self._R * n_active - self._gamma_C)
        rhs = (-1j / self._hbar) * eff_energy * psi + gain_loss * psi
        if self.batch_physics.any_nonzero("kinetic_relaxation_eta"):
            if psi_k is None:
                psi_k = self._fft(psi, **({"axis": -1} if self._ndim == 1 else {"axes": (-2, -1)}))
            lap_psi = self._ifft(self._minus_k_squared * psi_k, **({"axis": -1} if self._ndim == 1 else {"axes": (-2, -1)}))
            rhs = rhs + self._eta * n_active * self._hbar_over_2m * lap_psi
        return rhs.astype(self._complex_dtype, copy=False)

    def _can_skip_after_step(self, boundary_condition: BoundaryCondition) -> bool:
        absorption = getattr(boundary_condition, "absorption", None)
        return bool(getattr(absorption, "after_step_is_noop", False))

    def _generic_step(self, potential, pump, reservoir, boundary_condition, state,
                      h: float | None = None) -> StepReport | None:
        xp = self.xp
        h = self.config.solver.dt if h is None else h
        psi0_k = state.field_k
        psi0 = state.field if psi0_k is None else None
        if psi0_k is None:
            psi0_k = self._fft(psi0, **({"axis": -1} if self._ndim == 1 else {"axes": (-2, -1)})).astype(self._complex_dtype, copy=False)
        res0 = reservoir.get_state()
        pump_at = {}
        f = []
        derivatives = []
        for i, ci in enumerate(self._c):
            stage_time = state.t + ci * h
            if i == 0 and psi0 is not None and self.k_mask is None:
                psi_i = psi0
                psi_i_k = psi0_k
            else:
                psi_i_k = self._linear(ci, h, psi0_k)
                for j in range(i):
                    aij = self._a[i][j]
                    if aij:
                        if self._spinor:
                            psi_i_k += self._scalar(h * aij) * self._linear(ci - self._c[j], h, f[j])
                        else:
                            psi_i_k += self._scalar(h * aij) * self._phase(ci - self._c[j], h) * f[j]
                psi_i_k = psi_i_k.astype(self._complex_dtype, copy=False)
                psi_i = self._ifft(psi_i_k, **({"axis": -1} if self._ndim == 1 else {"axes": (-2, -1)})).astype(self._complex_dtype, copy=False)
            res_i = []
            for field, r0 in enumerate(res0):
                value = r0.copy()
                for j in range(i):
                    aij = self._a[i][j]
                    if aij:
                        value += self._scalar(h * aij) * derivatives[j][field]
                res_i.append(value.astype(self._real_dtype, copy=False))
            res_i = tuple(res_i)
            rho = psi_i.real * psi_i.real + psi_i.imag * psi_i.imag
            if ci not in pump_at:
                pump_at[ci] = evaluate_pump(pump, stage_time)
            stage_potential = (self._model_features.potential_at(stage_time)
                               if self._model_features.time_dependent_potential else potential)
            rhs = self._rhs_psi(psi_i, res_i, stage_potential, reservoir, rho, psi_i_k)
            if self._model_features.terms:
                rhs = rhs + self._model_features.extra_rhs(psi_i, res_i, stage_time)
            if self._model_features.drive is not None:
                rhs = rhs + self._model_features.drive_contribution(psi_i, stage_time)
            f.append(self._fft(rhs, **({"axis": -1} if self._ndim == 1 else {"axes": (-2, -1)})).astype(self._complex_dtype, copy=False))
            derivatives.append(self._reservoir_derivatives(
                self._model_features, psi_i, pump_at[ci], res_i, rho))
        psi_new_k = self._linear(1.0, h, psi0_k)
        for j, bj in enumerate(self._b):
            if bj:
                if self._spinor:
                    psi_new_k += self._scalar(h * bj) * self._linear(1.0 - self._c[j], h, f[j])
                else:
                    psi_new_k += self._scalar(h * bj) * self._phase(1.0 - self._c[j], h) * f[j]
        psi_new_k = psi_new_k.astype(self._complex_dtype, copy=False)
        if self.config.solver.adaptive:
            res_new = []
            for field, r0 in enumerate(res0):
                value = r0.copy()
                for j, bj in enumerate(self._b):
                    if bj:
                        value += self._scalar(h * bj) * derivatives[j][field]
                res_new.append(xp.maximum(value, 0).astype(self._real_dtype, copy=False))
            psi_start = (state._field if state._field is not None else
                         self._ifft(psi0_k, **({"axis": -1} if self._ndim == 1 else {"axes": (-2, -1)})))
            psi_new = self._ifft(psi_new_k, **({"axis": -1} if self._ndim == 1 else {"axes": (-2, -1)}))
            weights = tuple(b - float(b_hat) for b, b_hat in zip(self._b, self.tableau.b_hat))
            error = self._adaptive_error(h, psi_start, psi_new, psi0_k, f,
                                         res0, tuple(res_new), derivatives, weights)
            if error <= 1:
                state.field = psi_new.astype(self._complex_dtype, copy=False)
                state.field_k = psi_new_k
                reservoir.set_state(tuple(res_new))
                state.t += h
            return StepReport(error <= 1, error, None)
        if self._can_skip_after_step(boundary_condition):
            state.field = None
            state.field_k = psi_new_k
        else:
            state.field = boundary_condition.after_step_action(
                self._ifft(psi_new_k, **({"axis": -1} if self._ndim == 1 else {"axes": (-2, -1)})).astype(self._complex_dtype, copy=False)
            )
            state.field_k = self._fft(state.field, **({"axis": -1} if self._ndim == 1 else {"axes": (-2, -1)})).astype(self._complex_dtype, copy=False)
        res_new = []
        for field, r0 in enumerate(res0):
            value = r0.copy()
            for j, bj in enumerate(self._b):
                if bj:
                    value += self._scalar(h * bj) * derivatives[j][field]
            res_new.append(xp.maximum(value, 0).astype(self._real_dtype, copy=False))
        reservoir.set_state(tuple(res_new))

    def _adaptive_error(self, h, psi_start, psi_new, psi0_k, f,
                        res0, res_new, derivatives, weights):
        xp = self.xp
        axes = tuple(range(1, psi_new.ndim))

        def spectral_error(coefficients):
            field_k = xp.zeros_like(psi0_k)
            for j, coefficient in enumerate(coefficients):
                if coefficient:
                    if self._spinor:
                        field_k += self._scalar(h * coefficient) * self._linear(1.0 - self._c[j], h, f[j])
                    else:
                        field_k += self._scalar(h * coefficient) * self._phase(1.0 - self._c[j], h) * f[j]
            return field_k

        weights3 = (tuple(b - float(b_hat) for b, b_hat in zip(self._b, self.tableau.b_hat3))
                    if self.tableau.b_hat3 is not None else None)
        spectral = spectral_error(weights)
        if weights3 is not None:
            spectral = xp.stack((spectral, spectral_error(weights3)))
        field_errors = self._ifft(spectral, **({"axis": -1} if self._ndim == 1 else {"axes": (-2, -1)}))

        def estimator(coefficients, field_error):
            scale = self.config.solver.atol + self.config.solver.rtol * xp.maximum(xp.abs(psi_start), xp.abs(psi_new))
            magnitude = xp.abs(field_error)
            scaled = xp.where(scale > 0, magnitude / xp.where(scale > 0, scale, 1),
                              xp.where(magnitude == 0, 0, xp.inf))
            squares = xp.sum(scaled * scaled, axis=axes)
            count = psi_new[0].size
            for field, (r0, r1) in enumerate(zip(res0, res_new)):
                value = xp.zeros_like(r0)
                for j, coefficient in enumerate(coefficients):
                    if coefficient:
                        value += self._scalar(h * coefficient) * derivatives[j][field]
                scale = self.config.solver.atol + self.config.solver.rtol * xp.maximum(xp.abs(r0), xp.abs(r1))
                magnitude = xp.abs(value)
                scaled = xp.where(scale > 0, magnitude / xp.where(scale > 0, scale, 1),
                                  xp.where(magnitude == 0, 0, xp.inf))
                squares = squares + xp.sum(scaled * scaled, axis=axes)
                count += r0[0].size
            return squares, count

        error5, count = estimator(weights, field_errors[0] if weights3 is not None else field_errors)
        if weights3 is not None:
            error3, _ = estimator(weights3, field_errors[1])
            denominator = error5 + 0.01 * error3
            member_errors = xp.where(denominator > 0,
                                     error5 / xp.sqrt(xp.where(denominator > 0, denominator, 1) * count), 0)
        else:
            member_errors = xp.sqrt(error5 / count)
        error = float(xp.max(member_errors))
        return error if np.isfinite(error) else 1e300

    def step(self, model, state, dt=None):
        """Advance coupled field and reservoir through one Lawson RK step.

        Adaptive trials use the generic embedded tableau; fixed trials may
        use fused CUDA stages. An accepted fixed trial advances field,
        reservoir, time and tick.

        Parameters
        ----------
        model : Model
            Potential, pump, reservoir and optional terms.
        state : SimulationState
            Mutable real or Fourier field and time in ps.
        dt : float, optional
            Fixed steps accept None or the configured interval; adaptive trials
            require an explicit interval in ps.

        Returns
        -------
        StepReport
            Acceptance and embedded error for adaptive trials, or accepted
            fixed-step report.
        """
        if self.config.solver.adaptive and dt is None:
            raise ValueError(f"{type(self).__name__}: adaptive step requires dt")
        if not self.config.solver.adaptive:
            dt = self.fixed_step_dt(dt)
        potential = model.potential
        pump = model.pump
        reservoir = model.reservoir
        boundary_condition = model.boundary
        self.batch_physics.check(state.field_k if state._field is None else state.field,
                                 getattr(state, "components", 1))
        if self.config.solver.adaptive:
            return self._generic_step(potential, pump, reservoir, boundary_condition, state, dt)
        fused = self._cuda(reservoir)
        if fused is None:
            self._generic_step(potential, pump, reservoir, boundary_condition, state)
        else:
            fused.step(model, state)
        state.step += 1
        state.t = state.t0 + state.step * dt
        return ACCEPTED

    def advance(self, model, state, n_steps: int) -> None:
        """Advance nominal ticks, batching eligible fixed steps on CUDA.

        Adaptive trials use the shared controller. Fixed fused steps keep
        the periodic spectral field on device and advance reservoir state.

        Parameters
        ----------
        model : Model
            Physical model and reservoir.
        state : SimulationState
            Mutable field and time in ps.
        n_steps : int
            Number of configured time intervals.
        """
        if self.config.solver.adaptive:
            return super().advance(model, state, n_steps)
        reservoir = model.reservoir
        boundary_condition = model.boundary
        self.batch_physics.check(state.field_k if state._field is None else state.field,
                                 getattr(state, "components", 1))
        if n_steps <= 0:
            return
        fused = self._cuda(reservoir)
        if fused is None or not self._can_skip_after_step(boundary_condition):
            super().advance(model, state, n_steps)
        else:
            fused.advance(model, state, n_steps)


@register_solver("ifrk4-fft-cuda")
class IFRK4FFTCudaSolver(IFRKFFTCudaSolver):
    """Use the RK4 tableau regardless of the generic solver's setting."""
    capabilities = replace(IFRKFFTCudaSolver.capabilities, adaptive=False)
    tableau_name = "rk4"
