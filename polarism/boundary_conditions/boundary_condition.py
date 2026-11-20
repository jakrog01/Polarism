"""Boundary-condition helpers."""
from __future__ import annotations

from typing import TYPE_CHECKING, Union

from polarism.boundary_conditions.absorption import create_absorption_strategy
from polarism.boundary_conditions.absorption.absorption_strategy import (
    AbsorptionStrategy,
)
from polarism.config.simulation_parameters import PhysicsConstants
from polarism.config.batch_physics import BatchPhysics
from polarism.compute_engine import compute_engine

if TYPE_CHECKING:
    import cupy as cp
    import numpy as np

    from polarism.config.simulation_parameters import BoundaryConditionParameters
    from polarism.grid.simulation_grid import SimulationGrid


class BoundaryCondition:
    """Coordinate boundary potential and post-step attenuation.

    Attributes
    ----------
    absorption : AbsorptionStrategy
        Selected CAP, mask, or no-op strategy for the grid.
    """
    absorption: AbsorptionStrategy

    def __init__(
        self,
        grid: SimulationGrid,
        boundary_conditions_config: BoundaryConditionParameters,
        physics_constants: PhysicsConstants,
        dt: float,
        batch_physics=None,
    ):
        """Set up the boundary absorption strategy.

        Uses the configured model and grid state.

        Parameters
        ----------
        grid : SimulationGrid
            Simulation grid with spatial axes (nx,) or (ny, nx), coordinates in um.
        boundary_conditions_config : BoundaryConditionParameters
            Absorption type, edge width, and strength in 1/ps.
        physics_constants : PhysicsConstants
            Physical constants including hbar in meV ps.
        dt : float
            Solver step duration in ps.
        batch_physics : object
            Optional member-specific physical parameters."""
        self.absorption = create_absorption_strategy(
            grid, boundary_conditions_config, physics_constants
        )
        self.absorption.set_time_step(dt)
        if batch_physics:
            physics = BatchPhysics(physics_constants, batch_physics, compute_engine.xp, ndim=grid.ndim)
            if boundary_conditions_config.absorption == "cap" and "hbar" in physics.host:
                self.absorption.potential_dist = (
                    -0.5j * physics.get("hbar") * boundary_conditions_config.strength
                    * self.absorption.absorption_profile
                )

    def before_step_action(self) -> Union[np.ndarray, cp.ndarray]:
        """Return the boundary potential term.

        Uses the configured model and grid state.

        Returns
        -------
        array_like or float
            Complex potential in meV or scalar zero."""
        return self.absorption.get_potential_distribution()

    def after_step_action(
        self, psi: Union[np.ndarray, cp.ndarray]
    ) -> Union[np.ndarray, cp.ndarray]:
        """Apply the boundary action to psi.

        Uses the configured model and grid state.

        Parameters
        ----------
        psi : numpy.ndarray or cupy.ndarray
            Complex field shaped (batch, component, nx) or (batch, component, ny, nx).

        Returns
        -------
        array_like
            Field shaped like psi after optional attenuation."""
        return self.absorption.apply_absorption(psi)
