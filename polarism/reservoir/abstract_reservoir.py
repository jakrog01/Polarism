"""Reservoir interfaces."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Union

from polarism.config.simulation_parameters import PhysicsConstants, ReservoirParameters
from polarism.grid.simulation_grid import SimulationGrid
from polarism.results.result_node import ResultNode

if TYPE_CHECKING:
    import cupy as cp
    import numpy as np


class AbstractReservoir(ABC):
    """Define the interface for reservoir models."""

    def _public_density(self, field):
        """Return a public-shape view of a canonical reservoir field."""
        if getattr(self, "components", 1) == 2:
            return field if self._batched else field[0]
        return field[:, 0] if self._batched else field[0, 0]

    def _check_state_shape(self, state, shape):
        """Require every reservoir field to share the canonical field shape."""
        if any(field.shape != shape for field in state):
            raise ValueError(f"reservoir state shape must be {shape}")

    @abstractmethod
    def __init__(
        self,
        reservoir_config: ReservoirParameters,
        physics: PhysicsConstants,
        grid: SimulationGrid,
    ):
        """Set up the abstract reservoir.

        Uses the configured model and grid state.

        Parameters
        ----------
        reservoir_config : ReservoirParameters
            Reservoir type, component count, and result settings.
        physics : PhysicsConstants
            Physical rates in 1/ps and diffusion coefficients in um^2/ps.
        grid : SimulationGrid
            Simulation grid with spatial axes (nx,) or (ny, nx), coordinates in um.

        Raises
        ------
        NotImplementedError
            Concrete subclasses must implement this contract."""
        raise NotImplementedError

    @abstractmethod
    def step(
        self,
        dt: float,
        psi_mid: Union[np.ndarray, cp.ndarray],
        pump: Union[np.ndarray, cp.ndarray],
    ) -> None:
        """Advance canonical reservoir fields using a canonical condensate field.

        Uses the configured model and grid state.

        Parameters
        ----------
        dt : float
            Solver step duration in ps.
        psi_mid : numpy.ndarray or cupy.ndarray
            Complex midpoint field with canonical batch and component axes.
        pump : numpy.ndarray or cupy.ndarray
            Pump field or callable, as required by the caller.

        Raises
        ------
        NotImplementedError
            Concrete subclasses must implement this contract."""
        raise NotImplementedError

    @abstractmethod
    def get_reservoir_density(self) -> Union[np.ndarray, cp.ndarray]:
        """Return total density in the public scalar shape.

        Uses the configured model and grid state.

        Returns
        -------
        array_like or int
            Active density in public scalar/spinor shape, or zero.

        Raises
        ------
        NotImplementedError
            Concrete subclasses must implement this contract."""
        raise NotImplementedError

    @abstractmethod
    def make_result_nodes(self) -> list[ResultNode]:
        """Build the result nodes exposed by this object.

        Uses the configured model and grid state.

        Returns
        -------
        list[ResultNode]
            Result descriptors, empty when disabled.

        Raises
        ------
        NotImplementedError
            Concrete subclasses must implement this contract."""
        raise NotImplementedError

    @abstractmethod
    def get_state(self) -> tuple:
        """Return canonical ``(B, C_res, *S)`` state arrays.

        Uses the configured model and grid state.

        Returns
        -------
        tuple[array_like, ...]
            State fields in model order, each (batch, component, *grid.shape).

        Raises
        ------
        NotImplementedError
            Concrete subclasses must implement this contract."""
        raise NotImplementedError

    @abstractmethod
    def set_state(self, state: tuple) -> None:
        """Set canonical ``(B, C_res, *S)`` state arrays.

        Uses the configured model and grid state.

        Parameters
        ----------
        state : tuple
            State tuple in model order; each field is (batch, component, *grid.shape).

        Raises
        ------
        NotImplementedError
            Concrete subclasses must implement this contract."""
        raise NotImplementedError

    @abstractmethod
    def get_derivatives(self, psi, pump, state: tuple, rho=None) -> tuple:
        """Return canonical derivatives from canonical condensate and state arrays.

        Uses the configured model and grid state.

        Parameters
        ----------
        psi : object
            Complex field shaped (batch, component, nx) or (batch, component, ny, nx).
        pump : object
            Pump field or callable, as required by the caller.
        state : tuple
            State tuple in model order; each field is (batch, component, *grid.shape).
        rho : object
            Optional condensate density |psi|^2 shaped like psi.

        Returns
        -------
        tuple[array_like, ...]
            State time derivatives in model order, in density/ps.

        Raises
        ------
        NotImplementedError
            Concrete subclasses must implement this contract."""
        raise NotImplementedError

    def get_active_density(self, state: tuple):
        """Return the active reservoir density.

        Uses the configured model and grid state.

        Parameters
        ----------
        state : tuple
            State tuple in model order; each field is (batch, component, *grid.shape).

        Returns
        -------
        array_like or int
            Active state field in canonical shape, or zero."""
        return state[0]

    def get_inactive_density(self, state: tuple):
        """Return the inactive reservoir density, or zero if the model has none.

        Uses the configured model and grid state.

        Parameters
        ----------
        state : tuple
            State tuple in model order; each field is (batch, component, *grid.shape).

        Returns
        -------
        array_like or int
            Inactive state field in canonical shape, or zero."""
        return state[0] * 0.0
