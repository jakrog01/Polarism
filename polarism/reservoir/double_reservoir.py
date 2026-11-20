"""Two-reservoir model."""
from __future__ import annotations

from typing import TYPE_CHECKING, Union

from polarism.config.batch_physics import BatchPhysics
from polarism.compute_engine import compute_engine
from polarism.config.dtype_utils import real_dtype
from polarism.config.simulation_parameters import PhysicsConstants, ReservoirParameters
from polarism.grid.simulation_grid import SimulationGrid
from polarism.reservoir.abstract_reservoir import AbstractReservoir
from polarism.reservoir.laplacian import real_laplacian
from polarism.reservoir.reservoir_registry import register_reservoir
from polarism.results.result_node import ResultNode
from polarism.results.result_provider import ResultProvider

if TYPE_CHECKING:
    import cupy as cp
    import numpy as np


@register_reservoir("double")
class DoubleReservoir(AbstractReservoir, ResultProvider):
    """Evolve coupled active and inactive reservoir densities.

    State order is (nA, nI). The rates are dnI/dt = Pxy -
    (gamma_I + R_IA)*nI + R_AI*nA + reservoir_diffusion_I*Laplacian(nI)
    and dnA/dt = R_IA*nI - (gamma_A + R_AI + R*|psi|^2)*nA
    + reservoir_diffusion_A*Laplacian(nA).

    Attributes
    ----------
    nA, nI : numpy.ndarray or cupy.ndarray
        Active and inactive densities, each (batch, component, *grid.shape).
    R, gamma_A, gamma_I, R_IA, R_AI : float or array_like
        Scattering, decay, and transfer rates in 1/ps.
    reservoir_diffusion_A, reservoir_diffusion_I : float or array_like
        Diffusion coefficients in um^2/ps.
    dx, dy : float
        Grid spacing in um; dy is absent for a 1D grid.
    grid_type : str
        Periodic or closed-interval boundary convention.
    """
    state_names = ("nA", "nI")
    """Model coupled active and inactive reservoirs."""
    config: ReservoirParameters
    R: float
    gamma_I: float
    gamma_A: float
    R_IA: float
    R_AI: float
    reservoir_diffusion_I: float
    reservoir_diffusion_A: float
    dx: float
    dy: float
    grid_type: str
    nI: Union[np.ndarray, cp.ndarray]
    nA: Union[np.ndarray, cp.ndarray]

    def __init__(
        self,
        reservoir_config: ReservoirParameters,
        physics: PhysicsConstants,
        grid: SimulationGrid,
        precision: str = "double",
        batch_physics=None,
    ):
        """Set up the double reservoir.

        Uses the configured model and grid state.

        Parameters
        ----------
        reservoir_config : ReservoirParameters
            Reservoir type, component count, and result settings.
        physics : PhysicsConstants
            Physical rates in 1/ps and diffusion coefficients in um^2/ps.
        grid : SimulationGrid
            Simulation grid with spatial axes (nx,) or (ny, nx), coordinates in um.
        precision : str
            Floating precision, single or double.
        batch_physics : object
            Optional member-specific physical parameters."""
        self.xp = compute_engine.xp
        self.config = reservoir_config
        self.components = getattr(reservoir_config, "components", None) or (2 if getattr(physics, "spin", "scalar") == "spinor" else 1)
        self.batch_physics = BatchPhysics(physics, batch_physics, self.xp, precision, ndim=grid.ndim)
        self.R = self.batch_physics.get("R")
        self.gamma_I = self.batch_physics.get("gamma_I")
        self.gamma_A = self.batch_physics.get("gamma_A")
        self.R_IA = self.batch_physics.get("R_IA")
        self.R_AI = self.batch_physics.get("R_AI")
        self.reservoir_diffusion_I = self.batch_physics.get("reservoir_diffusion_I")
        self.reservoir_diffusion_A = self.batch_physics.get("reservoir_diffusion_A")
        self.dx = grid.dx
        self.dy = grid.dy if grid.ndim == 2 else None
        self.grid_type = grid.boundary
        self._spatial_shape = grid.shape
        self._batched = False
        rdtype = real_dtype(self.xp, precision)
        self.nI = self.xp.zeros((1, self.components, *grid.shape), dtype=rdtype)
        self.nA = self.xp.zeros((1, self.components, *grid.shape), dtype=rdtype)

    def reset(self, batch_size: int | None = None) -> None:
        """Reset zero density fields, optionally with a leading batch axis.

        Uses the configured model and grid state.

        Parameters
        ----------
        batch_size : int | None
            Positive batch count, or None for one unbatched state.

        Raises
        ------
        ValueError
            If batch_size is invalid."""
        if batch_size is not None and (isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1):
            raise ValueError("batch_size must be a positive integer")
        self._batched = batch_size is not None
        shape = (1 if batch_size is None else batch_size, self.components, *self._spatial_shape)
        self.nA = self.xp.zeros(shape, dtype=self.nA.dtype)
        self.nI = self.xp.zeros(shape, dtype=self.nI.dtype)

    def get_state(
        self,
    ) -> tuple[Union[np.ndarray, cp.ndarray], Union[np.ndarray, cp.ndarray]]:
        """Return the current state.

        Uses the configured model and grid state.

        Returns
        -------
        tuple[array_like, ...]
            State fields in model order, each (batch, component, *grid.shape)."""
        return (self.nA, self.nI)

    def set_state(
        self, state: tuple[Union[np.ndarray, cp.ndarray], Union[np.ndarray, cp.ndarray]]
    ) -> None:
        """Set the current state.

        Uses the configured model and grid state.

        Parameters
        ----------
        state : tuple[array_like, ...]
            State tuple in model order; each field is (batch, component, *grid.shape).
        cp.ndarray]] : object
            Model parameter used by this operation; see its configuration for units."""
        self._check_state_shape(state, self.nA.shape)
        self.nA = self.xp.maximum(state[0], 0).astype(self.nA.dtype, copy=False)
        self.nI = self.xp.maximum(state[1], 0).astype(self.nI.dtype, copy=False)

    def get_active_density(
        self,
        state: tuple[Union[np.ndarray, cp.ndarray], Union[np.ndarray, cp.ndarray]],
    ) -> Union[np.ndarray, cp.ndarray]:
        """Return the active reservoir density.

        Uses the configured model and grid state.

        Parameters
        ----------
        state : tuple[array_like, ...]
            State tuple in model order; each field is (batch, component, *grid.shape).

        Returns
        -------
        array_like or int
            Active state field in canonical shape, or zero."""
        return state[0]

    def get_inactive_density(
        self,
        state: tuple[Union[np.ndarray, cp.ndarray], Union[np.ndarray, cp.ndarray]],
    ) -> Union[np.ndarray, cp.ndarray]:
        """Return the inactive reservoir density.

        Uses the configured model and grid state.

        Parameters
        ----------
        state : tuple[array_like, ...]
            State tuple in model order; each field is (batch, component, *grid.shape).

        Returns
        -------
        array_like or int
            Inactive state field in canonical shape, or zero."""
        return state[1]

    def get_derivatives(
        self,
        psi: Union[np.ndarray, cp.ndarray],
        Pxy: Union[np.ndarray, cp.ndarray],
        state: tuple[Union[np.ndarray, cp.ndarray], Union[np.ndarray, cp.ndarray]],
        rho: Union[np.ndarray, cp.ndarray] | None = None,
    ) -> tuple[Union[np.ndarray, cp.ndarray], Union[np.ndarray, cp.ndarray]]:
        """Return the reservoir time derivatives.

        State order is (nA, nI). dnI/dt = Pxy - (gamma_I + R_IA)*nI + R_AI*nA + reservoir_diffusion_I*Laplacian(nI); dnA/dt = R_IA*nI - (gamma_A + R_AI + R*|psi|^2)*nA + reservoir_diffusion_A*Laplacian(nA).

        Parameters
        ----------
        psi : numpy.ndarray or cupy.ndarray
            Complex field shaped (batch, component, nx) or (batch, component, ny, nx).
        Pxy : numpy.ndarray or cupy.ndarray
            Pump rate field broadcastable to reservoir state shape.
        state : tuple[array_like, ...]
            State tuple in model order; each field is (batch, component, *grid.shape).
        rho : numpy.ndarray or cupy.ndarray
            Optional condensate density |psi|^2 shaped like psi.

        Returns
        -------
        tuple[array_like, ...]
            State time derivatives in model order, in density/ps."""
        self.batch_physics.check(psi, self.components)
        self._check_state_shape(state, psi.shape)
        nA, nI = state
        abs_psi2 = rho if rho is not None else psi.real * psi.real + psi.imag * psi.imag

        dnI = Pxy - (self.gamma_I + self.R_IA) * nI + self.R_AI * nA
        dnA = self.R_IA * nI - (self.gamma_A + self.R_AI + self.R * abs_psi2) * nA
        if self.batch_physics.any_nonzero("reservoir_diffusion_I"):
            dnI = dnI + self.reservoir_diffusion_I * real_laplacian(
                nI, self.xp, self.dx, self.dy, self.grid_type
            )
        if self.batch_physics.any_nonzero("reservoir_diffusion_A"):
            dnA = dnA + self.reservoir_diffusion_A * real_laplacian(
                nA, self.xp, self.dx, self.dy, self.grid_type
            )

        return (dnA, dnI)

    def step(
        self,
        dt: float,
        psi: Union[np.ndarray, cp.ndarray],
        Pxy: Union[np.ndarray, cp.ndarray],
    ) -> None:
        """Advance the reservoir by one time step.

        Uses the configured model and grid state.

        Parameters
        ----------
        dt : float
            Solver step duration in ps.
        psi : numpy.ndarray or cupy.ndarray
            Complex field shaped (batch, component, nx) or (batch, component, ny, nx).
        Pxy : numpy.ndarray or cupy.ndarray
            Pump rate field broadcastable to reservoir state shape.
        cp.ndarray] : object
            Model parameter used by this operation; see its configuration for units."""
        s0 = self.get_state()
        k1 = self.get_derivatives(psi, Pxy, s0)
        s_mid = (s0[0] + 0.5 * dt * k1[0], s0[1] + 0.5 * dt * k1[1])
        k2 = self.get_derivatives(psi, Pxy, s_mid)
        self.set_state((s0[0] + dt * k2[0], s0[1] + dt * k2[1]))

    def get_reservoir_density(self) -> Union[np.ndarray, cp.ndarray]:
        """Return the total reservoir density.

        Uses the configured model and grid state.

        Returns
        -------
        array_like or int
            Active density in public scalar/spinor shape, or zero."""
        return self._public_density(self.nA)

    def get_reservoir_densities(
        self,
    ) -> tuple[Union[np.ndarray, cp.ndarray], Union[np.ndarray, cp.ndarray]]:
        """Return the active and inactive reservoir densities.

        Uses the configured model and grid state.

        Returns
        -------
        tuple[array_like, array_like]
            Public density fields in state order."""
        return self._public_density(self.nA), self._public_density(self.nI)

    def make_result_nodes(self) -> list[ResultNode]:
        """Build the result nodes exposed by this object.

        Uses the configured model and grid state.

        Returns
        -------
        list[ResultNode]
            Result descriptors, empty when disabled."""
        nodes = []
        if self.config.expose_results:
            nodes.append(
                ResultNode(
                    "nA",
                    compute_fn=lambda **ctx: self._public_density(self.nA),
                    reduce_dim_fn=lambda f: float(f.max()),
                    cmap="viridis",
                    scaling=None,
                    clim=None,
                    expose=True,
                    save=True,
                    cut=None,
                    is_field=True,
                )
            )
            nodes.append(
                ResultNode(
                    "nI",
                    compute_fn=lambda **ctx: self._public_density(self.nI),
                    reduce_dim_fn=lambda f: float(f.max()),
                    cmap="plasma",
                    scaling=None,
                    clim=None,
                    expose=True,
                    save=True,
                    cut=None,
                    is_field=True,
                )
            )
            nodes.append(
                ResultNode(
                    "nA_max",
                    compute_fn=lambda **ctx: self.nA.max(),
                    reduce_dim_fn=lambda v: float(v),
                    cmap=None,
                    scaling=None,
                    clim=None,
                    expose=True,
                    save=True,
                    cut=None,
                    is_field=False,
                )
            )
            nodes.append(
                ResultNode(
                    "nI_max",
                    compute_fn=lambda **ctx: self.nI.max(),
                    reduce_dim_fn=lambda v: float(v),
                    cmap=None,
                    scaling=None,
                    clim=None,
                    expose=True,
                    save=True,
                    cut=None,
                    is_field=False,
                )
            )
        return nodes
