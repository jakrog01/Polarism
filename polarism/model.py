"""Simulation model and finite-difference reference right-hand side."""
from __future__ import annotations

from dataclasses import dataclass

from polarism.compute_engine import compute_engine
from polarism.dispersion import ParabolicDispersion


@dataclass(frozen=True)
class CoherentDrive:
    """Represent the coherent source and rotating-frame energy.

    The source in dψ/dt is -i F(r, t)/ħ, while the frame contributes
    +i E_p ψ/ħ to the same derivative.

    Attributes
    ----------
    spatial : array_like
        Spatial source amplitude F(r, 0), in meV times field amplitude;
        spatial axes are ``(nx,)`` or ``(ny, nx)``. Spin and batch axes
        may precede them, with one or two components.
    envelope : callable
        Scalar time envelope evaluated at time in ps.
    energy : float or array_like
        Rotating-frame energy E_p in meV.
    """
    spatial: object
    envelope: object
    energy: object


class Model:
    """Collect physical components and evaluate the reference field dynamics.

    Attributes
    ----------
    grid : SimulationGrid
        Spatial grid and boundary convention.
    physics : BatchPhysics
        Physical constants, possibly varying by batch member.
    potential : array_like
        Static potential including any absorber, in meV.
    pump : object
        Reservoir pump evaluated at simulation time in ps.
    reservoir : AbstractReservoir
        Reservoir state and rate equations.
    boundary : BoundaryCondition
        Boundary action applied by solvers after a step.
    components : int
        Number of condensate components: one for scalar, two for spinor.
    precision : str
        "single" or "double" numeric precision.
    xp : module
        NumPy or CuPy backend.
    potential_static : array_like or None
        Unmodulated external potential in meV.
    cap : array_like or None
        Complex absorbing potential in meV.
    potential_envelope : callable or None
        Dimensionless time multiplier evaluated in ps.
    time_dependent_potential : bool
        Whether potential_envelope is active.
    drive : CoherentDrive or None
        Coherent source and rotating-frame energy.
    noise : object or None
        Stochastic field update implementation.
    extra_noise : object or None
        Matched rate and kinetic relaxation noise update.
    terms : tuple[Term, ...]
        Extra real energy or rate coefficients.
    dispersion : object
        Kinetic dispersion strategy.
    pump_weights : array_like or None
        Per-spin reservoir pump multipliers, dimensionless.
    reservoir_components : int
        Number of reservoir spin channels, one or two.
    """

    def __init__(self, grid, physics, precision, potential, pump, reservoir,
                 boundary, noise=None, terms=(), dispersion=None, drive=None,
                 potential_static=None, cap=None, potential_envelope=None,
                 pump_weights=None, reservoir_components=1, extra_noise=None):
        """Bind the arrays and strategies used by the reference equations.

        Parameters
        ----------
        grid : SimulationGrid
            One- or two-dimensional simulation grid, in µm.
        physics : BatchPhysics
            Per-member physical constants.
        precision : str
            Solver precision setting, ``"single"`` or ``"double"``.
        potential : array_like
            Potential including absorption, in meV; spatial axes are
            ``(nx,)`` or ``(ny, nx)``.
        pump : object
            Reservoir pump source, evaluated at time in ps.
        reservoir : AbstractReservoir
            Reservoir rate model and state.
        boundary : BoundaryCondition
            Boundary action used after solver steps.
        noise : object, optional
            Stochastic field update, or ``None``.
        extra_noise : object, optional
            Matched rate and kinetic relaxation noise update, or ``None``.
        terms : iterable, optional
            Extra energy or rate terms contributing to the field equation.
        dispersion : object, optional
            Dispersion strategy; ``None`` selects parabolic dispersion.
        drive : CoherentDrive, optional
            Coherent source and rotating-frame energy.
        potential_static : array_like, optional
            Time-independent potential in meV, before the envelope and CAP.
        cap : array_like, optional
            Time-independent complex absorbing potential in meV.
        potential_envelope : callable, optional
            Dimensionless potential multiplier evaluated at time in ps.
        pump_weights : array_like, optional
            Per-spin pump weights for separate spin reservoirs.
        reservoir_components : int, optional
            Number of reservoir components, one or two.
        """
        self.grid = grid
        self.physics = physics
        self.precision = precision
        self.xp = compute_engine.xp
        self.potential = potential
        self.potential_static = potential_static
        self.cap = cap
        self.potential_envelope = potential_envelope
        self.time_dependent_potential = potential_envelope is not None
        self.drive = drive
        self._has_drive = drive is not None
        self.pump = pump
        self.reservoir = reservoir
        self.boundary = boundary
        self.noise = noise
        self.extra_noise = extra_noise
        self.terms = tuple(terms)
        self.dispersion = ParabolicDispersion() if dispersion is None else dispersion
        self._laplacian_buf = None
        self.components = 2 if getattr(physics.physics, "spin", "scalar") == "spinor" else 1
        self.pump_weights = pump_weights
        self.reservoir_components = reservoir_components

    def potential_at(self, t):
        """Evaluate ``V(r) f(t) + CAP`` without modulating absorption.

        Parameters
        ----------
        t : float
            Simulation time in ps.

        Returns
        -------
        array_like
            Potential in meV with the model's spatial shape.
        """
        if not self.time_dependent_potential:
            return self.potential
        if self.potential_static is None:
            raise ValueError("potential_static is required with potential_envelope")
        return self.potential_static * self.potential_envelope(t) + (0 if self.cap is None else self.cap)

    def drive_rhs(self, t):
        """Evaluate the source ``-i F(r, t)/ħ`` in field units per ps.

        Parameters
        ----------
        t : float
            Simulation time in ps.

        Returns
        -------
        array_like
            Coherent source over the spatial grid, in field units per ps.
        """
        return (-1j / self.physics.get("hbar")) * self.drive.spatial * self.drive.envelope(t)

    def drive_contribution(self, field, t):
        """Return (+i E_p/ħ)ψ - i F(r, t)/ħ.

        For V = g = k = 0 without reservoir, dψ/dt =
        (i E_p/ħ - γ_C/2)ψ - i F/ħ, so
        ψ_ss = (-i F/ħ)/(γ_C/2 - i E_p/ħ).

        Parameters
        ----------
        field : array_like
            Condensate field with axes ``(batch, component, ny, nx)`` in 2D.
        t : float
            Simulation time in ps.

        Returns
        -------
        array_like
            Rotating-frame and source derivative, in field units per ps.
        """
        return (1j / self.physics.get("hbar")) * self.drive.energy * field + self.drive_rhs(t)

    def extra_coefficients(self, field, reservoir_fields, t):
        """Sum the extra terms into ``(energy, rate)`` coefficients.

        Call only when ``terms`` is not empty.

        Parameters
        ----------
        field : array_like
            Condensate field with batch, component, and spatial axes.
        reservoir_fields : tuple of array_like
            Reservoir densities in inverse µm squared.
        t : float
            Simulation time in ps.

        Returns
        -------
        tuple
            Sum of energy coefficients in meV and rate coefficients in ps⁻¹.
        """
        energy = rate = 0
        for term in self.terms:
            value = term.coefficient(field, self.reservoir, reservoir_fields, t)
            if term.category == "energy":
                energy = energy + value
            else:
                rate = rate + value
        return energy, rate

    def extra_population_noise_rate(self, field, reservoir_fields, t):
        """Sum absolute population rates of configured local rate channels.

        Parameters
        ----------
        field : array_like
            Current field, shape ``(batch, component, *space)``.
        reservoir_fields : tuple of array_like
            Current reservoir densities in inverse spatial volume.
        t : float
            Current simulation time in ps.

        Returns
        -------
        array_like
            Nonnegative population rate in ps⁻¹, broadcast to the field shape.
        """
        rate = 0
        for term in self.terms:
            if term.category == "rate":
                rate = rate + 2 * self.xp.abs(
                    term.coefficient(field, self.reservoir, reservoir_fields, t))
        return self.xp.broadcast_to(rate, field.shape)

    def extra_rhs(self, field, reservoir_fields, t):
        """Evaluate ``(-i energy/ħ + rate) * field`` for extra terms.

        Parameters
        ----------
        field : array_like
            Condensate field with batch, component, and spatial axes.
        reservoir_fields : tuple of array_like
            Reservoir densities in inverse µm squared.
        t : float
            Simulation time in ps.

        Returns
        -------
        array_like
            Extra field derivative in field units per ps.
        """
        energy, rate = self.extra_coefficients(field, reservoir_fields, t)
        return (-1j / self.physics.get("hbar")) * energy * field + rate * field

    def rhs(self, field, reservoir_fields, t, out=None):
        """Evaluate the coupled finite-difference field and reservoir rates.

        For a scalar field, the implemented equation is::

            dψ/dt = -i/ħ [-(ħ²/2m) ∇²ψ
                    + (V + g_C|ψ|² + g_R n_A + g_I n_I)ψ]
                    + (R n_A - γ_C)ψ/2
                    + η n_A ħ ∇²ψ/(2m) + extra + drive

        Positive ``γ_C`` is loss; positive ``R n_A`` is gain. Spinor mode
        additionally includes opposite-spin density, Zeeman splitting, and
        TE–TM coupling through ``_spinor_rhs``.

        Parameters
        ----------
        field : array_like
            Complex condensate field with axes ``(batch, component, ny, nx)``
            in 2D or ``(batch, component, nx)`` in 1D.
        reservoir_fields : tuple of array_like
            Reservoir densities with batch, reservoir-component, and spatial
            axes, in inverse µm squared.
        t : float
            Simulation time in ps.
        out : array_like, optional
            Workspace for the field Laplacian, with the field's shape.

        Returns
        -------
        tuple
            Field derivative in field units per ps and reservoir derivatives
            in inverse µm squared per ps, preserving their input shapes.
        """
        if self.components == 2:
            return self._spinor_rhs(field, reservoir_fields, t, out)
        from polarism.laser.pump_field import evaluate_pump

        pump = evaluate_pump(self.pump, t)
        reservoir = self.reservoir
        physics = self.physics
        xp = self.xp
        res_derivs = reservoir.get_derivatives(field, pump, reservoir_fields)
        n_active = reservoir.get_active_density(reservoir_fields)
        n_inactive = reservoir.get_inactive_density(reservoir_fields)
        lap = out
        if lap is None:
            if (self._laplacian_buf is None or self._laplacian_buf.shape != field.shape
                    or self._laplacian_buf.dtype != field.dtype):
                self._laplacian_buf = xp.zeros_like(field)
            lap = self._laplacian_buf
        self._laplacian(field, lap)
        kinetic = -(physics.get("hbar")**2) / (2 * physics.get("m_eff")) * lap
        eff_energy = (
            self.potential_at(t)
            + physics.get("g_C") * xp.abs(field) ** 2
            + physics.get("g_R") * n_active
            + physics.get("g_I") * n_inactive
        )
        gain_loss = (
            physics.get("R") * n_active - physics.get("gamma_C")
        ) / 2.0
        eta = physics.get("kinetic_relaxation_eta")
        hbar_over_2m = physics.get("hbar") / (2.0 * physics.get("m_eff"))
        dfield = (-1j / physics.get("hbar")) * (
            kinetic + eff_energy * field
        ) + gain_loss * field + eta * n_active * hbar_over_2m * lap
        if self.terms:
            dfield = dfield + self.extra_rhs(field, reservoir_fields, t)
        if self._has_drive:
            dfield = dfield + self.drive_contribution(field, t)
        return dfield, res_derivs

    def _spinor_rhs(self, field, reservoir_fields, t, out=None):
        """Evaluate circular-basis spinor dynamics.

        The TE–TM contribution is ``-β(∂x ∓ i∂y)² ψ∓`` in energy,
        giving ``+β(kx ∓ i ky)²`` off diagonal in Fourier space.
        """
        from polarism.laser.pump_field import evaluate_pump

        xp = self.xp
        physics = self.physics
        pump = evaluate_pump(self.pump, t)
        if self.reservoir_components == 1:
            density = (field.real * field.real + field.imag * field.imag).sum(axis=1, keepdims=True)
            res_derivs = self.reservoir.get_derivatives(field[:, :1], pump, reservoir_fields, rho=density)
        else:
            res_derivs = self.reservoir.get_derivatives(field, pump * self.pump_weights, reservoir_fields)
        n_active = self.reservoir.get_active_density(reservoir_fields)
        n_inactive = self.reservoir.get_inactive_density(reservoir_fields)
        lap = out
        if lap is None:
            if (self._laplacian_buf is None or self._laplacian_buf.shape != field.shape
                    or self._laplacian_buf.dtype != field.dtype):
                self._laplacian_buf = xp.zeros_like(field)
            lap = self._laplacian_buf
        self._laplacian(field, lap)
        density = xp.abs(field) ** 2
        other_density = density[:, ::-1]
        zeeman_sign = xp.asarray([1, -1], dtype=density.dtype).reshape((1, 2, *(1,) * self.grid.ndim))
        kinetic = -(physics.get("hbar")**2) / (2 * physics.get("m_eff")) * lap
        eff_energy = (
            self.potential_at(t) + physics.get("g_C") * density
            + physics.get("alpha_2") * other_density
            + physics.get("zeeman") * zeeman_sign / 2
            + physics.get("g_R") * n_active + physics.get("g_I") * n_inactive
        )
        gain_loss = (physics.get("R") * n_active - physics.get("gamma_C")) / 2.0
        eta = physics.get("kinetic_relaxation_eta")
        hbar_over_2m = physics.get("hbar") / (2.0 * physics.get("m_eff"))
        dfield = (-1j / physics.get("hbar")) * (
            kinetic + eff_energy * field + self._te_tm_energy(field)
        ) + gain_loss * field + eta * n_active * hbar_over_2m * lap
        if self.terms:
            dfield = dfield + self.extra_rhs(field, reservoir_fields, t)
        if self._has_drive:
            dfield = dfield + self.drive_contribution(field, t)
        return dfield, res_derivs

    def _te_tm_energy(self, field):
        """Use central ∂xx−∂yy and a nine-point central ∂xy stencil.

        Periodic edges wrap. Closed-interval edges mirror the adjacent
        interior value, so the normal derivative and corner cross term vanish.
        """
        beta = self.physics.get("te_tm")
        if not self.physics.any_nonzero("te_tm"):
            return 0
        xp = self.xp
        other = field[:, ::-1]
        dx = self.grid.dx
        if self.grid.boundary == "periodic":
            dxx = (xp.roll(other, -1, axis=-1) - 2 * other + xp.roll(other, 1, axis=-1)) / dx**2
            if self.grid.ndim == 1:
                return -beta * dxx
            dy = self.grid.dy
            dyy = (xp.roll(other, -1, axis=-2) - 2 * other + xp.roll(other, 1, axis=-2)) / dy**2
            dxy = (xp.roll(xp.roll(other, -1, axis=-2), -1, axis=-1)
                   - xp.roll(xp.roll(other, -1, axis=-2), 1, axis=-1)
                   - xp.roll(xp.roll(other, 1, axis=-2), -1, axis=-1)
                   + xp.roll(xp.roll(other, 1, axis=-2), 1, axis=-1)) / (4 * dx * dy)
        else:
            padded = xp.pad(other, ((0, 0), (0, 0), *((1, 1),) * self.grid.ndim), mode="reflect")
            if self.grid.ndim == 1:
                dxx = (padded[..., 2:] - 2 * other + padded[..., :-2]) / dx**2
                return -beta * dxx
            dy = self.grid.dy
            dxx = (padded[..., 1:-1, 2:] - 2 * other + padded[..., 1:-1, :-2]) / dx**2
            dyy = (padded[..., 2:, 1:-1] - 2 * other + padded[..., :-2, 1:-1]) / dy**2
            dxy = (padded[..., 2:, 2:] - padded[..., 2:, :-2]
                   - padded[..., :-2, 2:] + padded[..., :-2, :-2]) / (4 * dx * dy)
        cross = xp.stack((-2j * dxy[:, 0], 2j * dxy[:, 1]), axis=1)
        return -beta * (dxx - dyy + cross)

    def _laplacian(self, field, out):
        """Apply the grid's finite-difference Laplacian."""
        xp = self.xp
        dx = self.grid.dx
        if self.grid.boundary == "periodic":
            if self.grid.ndim == 1:
                out[:] = (xp.roll(field, -1, axis=-1) - 2 * field
                          + xp.roll(field, 1, axis=-1)) / (dx**2)
            else:
                dy = self.grid.dy
                out[:] = (
                    xp.roll(field, -1, axis=-2) - 2 * field + xp.roll(field, 1, axis=-2)
                ) / (dy**2) + (
                    xp.roll(field, -1, axis=-1) - 2 * field + xp.roll(field, 1, axis=-1)
                ) / (dx**2)
            return
        if self.grid.boundary != "closed-interval":
            raise ValueError(f"Unknown grid_type: {self.grid.boundary}")
        if self.grid.ndim == 1:
            out[..., 1:-1] = (field[..., 2:] - 2 * field[..., 1:-1]
                              + field[..., :-2]) / (dx**2)
            out[..., 0] = 2 * (field[..., 1] - field[..., 0]) / (dx**2)
            out[..., -1] = 2 * (field[..., -2] - field[..., -1]) / (dx**2)
            return
        dy = self.grid.dy
        nx, ny = self.grid.nx, self.grid.ny
        out.fill(0)
        if ny > 2 and nx > 2:
            out[..., 1:-1, 1:-1] = (field[..., 2:, 1:-1] - 2 * field[..., 1:-1, 1:-1] + field[..., :-2, 1:-1]) / (dy**2) + (field[..., 1:-1, 2:] - 2 * field[..., 1:-1, 1:-1] + field[..., 1:-1, :-2]) / (dx**2)
        if nx > 2:
            out[..., 0, 1:-1] = 2 * (field[..., 1, 1:-1] - field[..., 0, 1:-1]) / (dy**2) + (field[..., 0, 2:] - 2 * field[..., 0, 1:-1] + field[..., 0, :-2]) / (dx**2)
            out[..., -1, 1:-1] = 2 * (field[..., -2, 1:-1] - field[..., -1, 1:-1]) / (dy**2) + (field[..., -1, 2:] - 2 * field[..., -1, 1:-1] + field[..., -1, :-2]) / (dx**2)
        if ny > 2:
            out[..., 1:-1, 0] = (field[..., 2:, 0] - 2 * field[..., 1:-1, 0] + field[..., :-2, 0]) / (dy**2) + 2 * (field[..., 1:-1, 1] - field[..., 1:-1, 0]) / (dx**2)
            out[..., 1:-1, -1] = (field[..., 2:, -1] - 2 * field[..., 1:-1, -1] + field[..., :-2, -1]) / (dy**2) + 2 * (field[..., 1:-1, -2] - field[..., 1:-1, -1]) / (dx**2)
        out[..., 0, 0] = 2 * (field[..., 1, 0] - field[..., 0, 0]) / (dy**2) + 2 * (field[..., 0, 1] - field[..., 0, 0]) / (dx**2)
        out[..., 0, -1] = 2 * (field[..., 1, -1] - field[..., 0, -1]) / (dy**2) + 2 * (field[..., 0, -2] - field[..., 0, -1]) / (dx**2)
        out[..., -1, 0] = 2 * (field[..., -2, 0] - field[..., -1, 0]) / (dy**2) + 2 * (field[..., -1, 1] - field[..., -1, 0]) / (dx**2)
        out[..., -1, -1] = 2 * (field[..., -2, -1] - field[..., -1, -1]) / (dy**2) + 2 * (field[..., -1, -2] - field[..., -1, -1]) / (dx**2)
