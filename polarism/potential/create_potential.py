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
    ndarray
        Finite real or complex floating potential in meV, shape grid.shape.

    Raises
    ------
    ValueError
        If a factory returns a wrong shape, dtype or nonfinite values."""
    from polarism.compute_engine import compute_engine
    xp = compute_engine.xp
    Y = xp.zeros_like(grid.X) if grid.ndim == 1 else grid.Y
    factory = available_potentials.lookup(potential_config.potential_type)
    if potential_config.potential_type == "profile":
        result = xp.asarray(factory(grid.X, Y, potential_config, grid))
    else:
        result = xp.asarray(factory(grid.X, Y, potential_config))
    if result.shape != grid.shape:
        raise ValueError(f"Potential returned shape {result.shape}, expected {grid.shape}")
    if result.dtype.kind not in "fc":
        raise ValueError("Potential must return a real or complex floating array")
    if not bool(xp.all(xp.isfinite(result))):
        raise ValueError("Potential must contain only finite values")
    return result
