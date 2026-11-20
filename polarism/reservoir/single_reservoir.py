"""Single-reservoir model."""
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


@register_reservoir("single")
class SingleReservoir(AbstractReservoir, ResultProvider):
    """Evolve one pumped active reservoir density.

    State order is (nR,). Its rate is dnR/dt = Pxy -
    (gamma_r + R*|psi|^2)*nR + reservoir_diffusion_R*Laplacian(nR).

    Attributes
    ----------
    nR : numpy.ndarray or cupy.ndarray
        Active density, shape (batch, component, *grid.shape).
    R, gamma_r : float or array_like
        Stimulated scattering and decay rates in 1/ps.
    reservoir_diffusion_R : float or array_like
        Active reservoir diffusivity in um^2/ps.
    dx, dy : float
        Grid spacing in um; dy is absent for a 1D grid.
    grid_type : str
        Periodic or closed-interval boundary convention.
    """
    state_names = ("nR",)
    """Model a single active reservoir."""
    config: ReservoirParameters
    R: float
    gamma_r: float
    reservoir_diffusion_R: float
    dx: float
    dy: float
    grid_type: str
    nR: Union[np.ndarray, cp.ndarray]

    def __init__(
        self,
        reservoir_config: ReservoirParameters,
        physics: PhysicsConstants,
        grid: SimulationGrid,
        precision: str = "double",
        batch_physics=None,
    ):
        """Set up the single reservoir.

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
        self.gamma_r = self.batch_physics.get("gamma_R")
        self.reservoir_diffusion_R = self.batch_physics.get("reservoir_diffusion_R")
        self.dx = grid.dx
        self.dy = grid.dy if grid.ndim == 2 else None
        self.grid_type = grid.boundary
        self._spatial_shape = grid.shape
        self._batched = False
        self.nR = self.xp.zeros((1, self.components, *grid.shape), dtype=real_dtype(self.xp, precision))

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
        self.nR = self.xp.zeros(shape, dtype=self.nR.dtype)

    def get_state(self) -> tuple[Union[np.ndarray, cp.ndarray]]:
        """Return the current state.

        Uses the configured model and grid state.

        Returns
        -------
        tuple[array_like, ...]
            State fields in model order, each (batch, component, *grid.shape)."""
        return (self.nR,)

    def set_state(self, state: tuple[Union[np.ndarray, cp.ndarray]]) -> None:
        """Set the current state.

        Uses the configured model and grid state.

        Parameters
        ----------
        state : tuple[array_like, ...]
            State tuple in model order; each field is (batch, component, *grid.shape).
        cp.ndarray]] : object
            Model parameter used by this operation; see its configuration for units."""
        self._check_state_shape(state, self.nR.shape)
        self.nR = self.xp.maximum(state[0], 0).astype(self.nR.dtype, copy=False)

    def get_active_density(
        self, state: tuple[Union[np.ndarray, cp.ndarray]]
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

    def get_derivatives(
        self,
        psi: Union[np.ndarray, cp.ndarray],
        Pxy: Union[np.ndarray, cp.ndarray],
        state: tuple[Union[np.ndarray, cp.ndarray]],
        rho: Union[np.ndarray, cp.ndarray] | None = None,
    ) -> tuple[Union[np.ndarray, cp.ndarray]]:
        """Return the reservoir time derivatives.

        State order is (nR,). dnR/dt = Pxy - (gamma_r + R*|psi|^2)*nR + reservoir_diffusion_R*Laplacian(nR).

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
        nR = state[0]
        abs_psi2 = rho if rho is not None else psi.real * psi.real + psi.imag * psi.imag
        dnR = Pxy - (self.gamma_r + self.R * abs_psi2) * nR
        if self.batch_physics.any_nonzero("reservoir_diffusion_R"):
            dnR = dnR + self.reservoir_diffusion_R * real_laplacian(
                nR, self.xp, self.dx, self.dy, self.grid_type
            )
        return (dnR,)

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
        (k1,) = self.get_derivatives(psi, Pxy, s0)
        s_mid = (s0[0] + 0.5 * dt * k1,)
        (k2,) = self.get_derivatives(psi, Pxy, s_mid)
        self.set_state((s0[0] + dt * k2,))

    def get_reservoir_density(self) -> Union[np.ndarray, cp.ndarray]:
        """Return the total reservoir density.

        Uses the configured model and grid state.

        Returns
        -------
        array_like or int
            Active density in public scalar/spinor shape, or zero."""
        return self._public_density(self.nR)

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
                    "N_R",
                    compute_fn=lambda **ctx: self._public_density(self.nR),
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
                    "N_R_max",
                    compute_fn=lambda **ctx: self.nR.max(),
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
