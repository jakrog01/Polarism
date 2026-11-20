"""Quadratic two-reservoir model.

State variables
---------------
nR : active reservoir density
    Fed by quadratic transfer from the inactive reservoir:
    ``kappa * nI²``.  Drives stimulated scattering into the condensate.
nI : inactive reservoir density
    Directly fed by the external pump ``P(x,y,t)``.

Equations of motion (state order: ``(nR, nI)``)
-------------------------------------------------
``dnR/dt = kappa * nI² - gammaR * nR - R * nR * abs(psi)^2``
``dnI/dt = P(x,y,t) - kappa * nI² - gammaI * nI``

The active density ``nR`` is passed to the GPE as the reservoir source term.
"""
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


_QDOUBLE_RHS_KERNELS: dict[tuple[str, int], object] = {}


@register_reservoir("quadratic-double")
class QuadraticDoubleReservoir(AbstractReservoir, ResultProvider):
    """Evolve quadratic transfer from inactive to active density.

    State order is (nR, nI). The rates are dnR/dt = kappa*nI^2 -
    gamma_R*nR - R*nR*|psi|^2 + reservoir_diffusion_R*Laplacian(nR)
    and dnI/dt = Pxy - kappa*nI^2 - gamma_I*nI
    + reservoir_diffusion_I*Laplacian(nI).

    Attributes
    ----------
    nR, nI : numpy.ndarray or cupy.ndarray
        Active and inactive densities, each (batch, component, *grid.shape).
    R, gamma_R, gamma_I : float or array_like
        Scattering and decay rates in 1/ps.
    kappa : float or array_like
        Quadratic transfer coefficient for kappa*nI^2.
    reservoir_diffusion_R, reservoir_diffusion_I : float or array_like
        Diffusion coefficients in um^2/ps.
    dx, dy : float
        Grid spacing in um; dy is absent for a 1D grid.
    grid_type : str
        Periodic or closed-interval boundary convention.
    """
    state_names = ("nR", "nI")
    """Two-reservoir model with quadratic inactive→active transfer."""

    config: ReservoirParameters
    R: float
    gamma_R: float
    gamma_I: float
    kappa: float
    reservoir_diffusion_I: float
    reservoir_diffusion_R: float
    dx: float
    dy: float
    grid_type: str
    nR: Union["np.ndarray", "cp.ndarray"]
    nI: Union["np.ndarray", "cp.ndarray"]

    def __init__(
        self,
        reservoir_config: ReservoirParameters,
        physics: PhysicsConstants,
        grid: SimulationGrid,
        precision: str = "double",
        batch_physics=None,
    ) -> None:
        """Set up the quadratic double reservoir.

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
        self.gamma_R = self.batch_physics.get("gamma_R")
        self.gamma_I = self.batch_physics.get("gamma_I")
        self.kappa = self.batch_physics.get("kappa")
        self.reservoir_diffusion_I = self.batch_physics.get("reservoir_diffusion_I")
        self.reservoir_diffusion_R = self.batch_physics.get("reservoir_diffusion_R")
        self.dx = grid.dx
        self.dy = grid.dy if grid.ndim == 2 else None
        self.grid_type = grid.boundary
        self._spatial_shape = grid.shape
        self._batched = False
        rdtype = real_dtype(self.xp, precision)
        self.nR = self.xp.zeros((1, self.components, *grid.shape), dtype=rdtype)
        self.nI = self.xp.zeros((1, self.components, *grid.shape), dtype=rdtype)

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
        self.nI = self.xp.zeros(shape, dtype=self.nI.dtype)

    def get_state(
        self,
    ) -> tuple[Union["np.ndarray", "cp.ndarray"], Union["np.ndarray", "cp.ndarray"]]:
        """Return the current reservoir state as ``(nR, nI)``.

        Uses the configured model and grid state.

        Returns
        -------
        tuple[array_like, ...]
            State fields in model order, each (batch, component, *grid.shape)."""
        return (self.nR, self.nI)

    def set_state(
        self,
        state: tuple[
            Union["np.ndarray", "cp.ndarray"], Union["np.ndarray", "cp.ndarray"]
        ],
    ) -> None:
        """Set the reservoir state from ``(nR, nI)``.

        Uses the configured model and grid state.

        Parameters
        ----------
           Union["np.ndarray"
        state : tuple[array_like, ...]
            State tuple in model order; each field is (batch, component, *grid.shape).
        "cp.ndarray"]
        ] : object
            Model parameter used by this operation; see its configuration for units."""
        self._check_state_shape(state, self.nR.shape)
        self.nR = self.xp.maximum(state[0], 0).astype(self.nR.dtype, copy=False)
        self.nI = self.xp.maximum(state[1], 0).astype(self.nI.dtype, copy=False)

    def get_active_density(
        self,
        state: tuple[
            Union["np.ndarray", "cp.ndarray"], Union["np.ndarray", "cp.ndarray"]
        ],
    ) -> Union["np.ndarray", "cp.ndarray"]:
        """Return the active reservoir density ``nR``.

        Uses the configured model and grid state.

        Parameters
        ----------
           Union["np.ndarray"
        state : tuple[array_like, ...]
            State tuple in model order; each field is (batch, component, *grid.shape).
       ] : object

        Returns
        -------
        array_like or int
            Active state field in canonical shape, or zero."""
        return state[0]

    def get_inactive_density(
        self,
        state: tuple[
            Union["np.ndarray", "cp.ndarray"], Union["np.ndarray", "cp.ndarray"]
        ],
    ) -> Union["np.ndarray", "cp.ndarray"]:
        """Return the inactive reservoir density ``nI``.

        Uses the configured model and grid state.

        Parameters
        ----------
           Union["np.ndarray"
        state : tuple[array_like, ...]
            State tuple in model order; each field is (batch, component, *grid.shape).
       ] : object

        Returns
        -------
        array_like or int
            Inactive state field in canonical shape, or zero."""
        return state[1]

    def get_derivatives(
        self,
        psi: Union["np.ndarray", "cp.ndarray"],
        Pxy: Union["np.ndarray", "cp.ndarray"],
        state: tuple[
            Union["np.ndarray", "cp.ndarray"], Union["np.ndarray", "cp.ndarray"]
        ],
        rho: Union["np.ndarray", "cp.ndarray"] | None = None,
    ) -> tuple[
        Union["np.ndarray", "cp.ndarray"], Union["np.ndarray", "cp.ndarray"]
    ]:
        """Return time derivatives ``(dnR, dnI)``.

        State order is (nR, nI). dnR/dt = kappa*nI^2 - gamma_R*nR - R*nR*|psi|^2 + reservoir_diffusion_R*Laplacian(nR); dnI/dt = Pxy - kappa*nI^2 - gamma_I*nI + reservoir_diffusion_I*Laplacian(nI).

        Parameters
        ----------
        psi : numpy.ndarray or cupy.ndarray
            Complex field shaped (batch, component, nx) or (batch, component, ny, nx).
        Pxy : numpy.ndarray or cupy.ndarray
            Pump rate field broadcastable to reservoir state shape.
           Union["np.ndarray"
        state : tuple[array_like, ...]
            State tuple in model order; each field is (batch, component, *grid.shape).
       ] : object
        rho : numpy.ndarray or cupy.ndarray
            Optional condensate density |psi|^2 shaped like psi.

        Returns
        -------
        tuple[array_like, ...]
            State time derivatives in model order, in density/ps.

        Raises
        ------
        TypeError
            If a CuPy kernel receives mismatched density dtype.
        ValueError
            If pump or state trailing grid shape disagrees."""
        self.batch_physics.check(psi, self.components)
        self._check_state_shape(state, psi.shape)
        nR, nI = state
        abs_psi2 = rho if rho is not None else psi.real * psi.real + psi.imag * psi.imag

        spatial = self._spatial_shape
        if nR.shape[-len(spatial):] != spatial or nI.shape[-len(spatial):] != spatial:
            raise ValueError(
                "reservoir state and psi must share trailing grid shape, "
                f"got nR={nR.shape}, nI={nI.shape}, psi={psi.shape}"
            )
        if Pxy.shape[-len(spatial):] != spatial:
            raise ValueError(
                "pump and psi must share trailing grid shape, "
                f"got pump={Pxy.shape}, psi={psi.shape}"
            )

        kernel = self._get_qdouble_rhs_kernel()
        if kernel is None:
            transfer = self.kappa * nI * nI
            dnR = transfer - self.gamma_R * nR - self.R * nR * abs_psi2
            dnI = Pxy - transfer - self.gamma_I * nI
        else:
            if abs_psi2.dtype != self.nR.dtype:
                raise TypeError(
                    "rho and reservoir dtypes must match for qdouble_rhs, "
                    f"got rho={abs_psi2.dtype}, reservoir={self.nR.dtype}"
                )
            dnR, dnI = kernel(
                nR,
                nI,
                abs_psi2,
                Pxy,
                self.kappa,
                self.gamma_R,
                self.gamma_I,
                self.R,
            )

        if self.batch_physics.any_nonzero("reservoir_diffusion_R"):
            dnR = dnR + self.reservoir_diffusion_R * real_laplacian(
                nR, self.xp, self.dx, self.dy, self.grid_type
            )
        if self.batch_physics.any_nonzero("reservoir_diffusion_I"):
            dnI = dnI + self.reservoir_diffusion_I * real_laplacian(
                nI, self.xp, self.dx, self.dy, self.grid_type
            )

        return (dnR, dnI)

    def _get_qdouble_rhs_kernel(self):
        if getattr(self.xp, "__name__", "") != "cupy":
            return None
        dtype_name = self.nR.dtype.name
        device_id = int(self.xp.cuda.runtime.getDevice())
        cache_key = (dtype_name, device_id)
        kernel = _QDOUBLE_RHS_KERNELS.get(cache_key)
        if kernel is not None:
            return kernel
        kernel = self.xp.ElementwiseKernel(
            "T nR, T nI, T rho, T Pxy, T kappa, T gammaR, T gammaI, T R",
            "T dnR, T dnI",
            """
            T transfer = kappa * nI * nI;
            dnR = transfer - gammaR * nR - R * nR * rho;
            dnI = Pxy - transfer - gammaI * nI;
            """,
            f"qdouble_rhs_{dtype_name}",
        )
        _QDOUBLE_RHS_KERNELS[cache_key] = kernel
        return kernel

    def step(
        self,
        dt: float,
        psi: Union["np.ndarray", "cp.ndarray"],
        Pxy: Union["np.ndarray", "cp.ndarray"],
    ) -> None:
        """Advance the reservoir by one time step with midpoint RK2.

        Uses the configured model and grid state.

        Parameters
        ----------
        dt : float
            Solver step duration in ps.
        psi : numpy.ndarray or cupy.ndarray
            Complex field shaped (batch, component, nx) or (batch, component, ny, nx).
        Pxy : numpy.ndarray or cupy.ndarray
            Pump rate field broadcastable to reservoir state shape.
        "cp.ndarray"] : object
            Model parameter used by this operation; see its configuration for units."""
        s0 = self.get_state()
        k1 = self.get_derivatives(psi, Pxy, s0)
        s_mid = (s0[0] + 0.5 * dt * k1[0], s0[1] + 0.5 * dt * k1[1])
        k2 = self.get_derivatives(psi, Pxy, s_mid)
        self.set_state((s0[0] + dt * k2[0], s0[1] + dt * k2[1]))

    def get_reservoir_density(self) -> Union["np.ndarray", "cp.ndarray"]:
        """Return the active reservoir density ``nR``.

        Uses the configured model and grid state.

        Returns
        -------
        array_like or int
            Active density in public scalar/spinor shape, or zero."""
        return self._public_density(self.nR)

    def get_reservoir_densities(
        self,
    ) -> tuple[Union["np.ndarray", "cp.ndarray"], Union["np.ndarray", "cp.ndarray"]]:
        """Return ``(nR, nI)``.

        Uses the configured model and grid state.

        Returns
        -------
        tuple[array_like, array_like]
            Public density fields in state order."""
        return self._public_density(self.nR), self._public_density(self.nI)

    def make_result_nodes(self) -> list[ResultNode]:
        """Build result nodes exposed by this reservoir.

        Uses the configured model and grid state.

        Returns
        -------
        list[ResultNode]
            Result descriptors, empty when disabled."""
        nodes: list[ResultNode] = []
        if self.config.expose_results:
            nodes.append(
                ResultNode(
                    "nR",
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
                    "nR_max",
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
