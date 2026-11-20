"""Absorption factory helpers."""
from __future__ import annotations

from typing import TYPE_CHECKING

from polarism.boundary_conditions.absorption.absorption_registry import (
    available_absorptions,
)

if TYPE_CHECKING:
    from polarism.boundary_conditions.absorption.absorption_strategy import (
        AbsorptionStrategy,
    )
    from polarism.config.simulation_parameters import (
        BoundaryConditionParameters,
        PhysicsConstants,
    )
    from polarism.grid.simulation_grid import SimulationGrid


def create_absorption_strategy(
    grid: SimulationGrid,
    boundary_conditions_config: BoundaryConditionParameters,
    physics_constants: PhysicsConstants,
) -> AbsorptionStrategy:
    """Create absorption strategy.

    Uses the configured model and grid state.

    Parameters
    ----------
    grid : SimulationGrid
        Simulation grid with spatial axes (nx,) or (ny, nx), coordinates in um.
    boundary_conditions_config : BoundaryConditionParameters
        Absorption type, edge width, and strength in 1/ps.
    physics_constants : PhysicsConstants
        Physical constants including hbar in meV ps.

    Returns
    -------
    AbsorptionStrategy
        Configured strategy instance."""
    return available_absorptions.lookup(boundary_conditions_config.absorption)(
        grid, boundary_conditions_config, physics_constants
    )
