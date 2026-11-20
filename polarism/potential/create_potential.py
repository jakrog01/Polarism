"""Potential factory helpers."""
from __future__ import annotations

from typing import TYPE_CHECKING, Union

from polarism.config.simulation_parameters import PotentialParameters
from polarism.potential.potential_registry import available_potentials
from polarism.grid.simulation_grid import SimulationGrid

if TYPE_CHECKING:
    import cupy as cp
    import numpy as np


def create_potential(
    potential_config: PotentialParameters, grid: SimulationGrid
) -> Union[np.ndarray, cp.ndarray]:
    """Create potential.

    Uses the configured model and grid state.

    Parameters
    ----------
    potential_config : PotentialParameters
        Potential kind, well positions and widths in um, amplitudes in meV.
    grid : SimulationGrid
        Simulation grid with spatial axes (nx,) or (ny, nx), coordinates in um.

    Returns
    -------
    array_like
        Potential field in meV, shape grid.shape."""
    from polarism.compute_engine import compute_engine
    Y = compute_engine.xp.zeros_like(grid.X) if grid.ndim == 1 else grid.Y
    factory = available_potentials.lookup(potential_config.potential_type)
    if potential_config.potential_type == "profile":
        return factory(grid.X, Y, potential_config, grid)
    return factory(grid.X, Y, potential_config)
