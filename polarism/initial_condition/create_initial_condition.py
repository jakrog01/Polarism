"""Initial-condition factory helpers."""
from __future__ import annotations

from polarism.config.simulation_parameters import InitialConditionParameters
from polarism.initial_condition.initial_condition_registry import available_initial_conditions


def create_initial_condition(grid, cfg: InitialConditionParameters, xp, cdtype):
    """Build the selected deterministic starting field.

    Returning None for "zero" preserves the caller's noise-only field.

    Parameters
    ----------
    grid : SimulationGrid
        Spatial mesh of shape (nx,) or (ny, nx).
    cfg : InitialConditionParameters
        Registered type and its field parameters.
    xp : module
        NumPy or CuPy destination backend.
    cdtype : dtype
        Complex output dtype.

    Returns
    -------
    ndarray or None
        Complex field of grid.shape or (2, *grid.shape), in
        sqrt(1/um^2), or None for "zero".

    Raises
    ------
    ValueError
        If a factory returns a shape incompatible with the grid;
        registry and factory validation errors propagate.
    """
    factory = available_initial_conditions.lookup(cfg.type)
    if cfg.type == "zero":
        return None
    psi = factory(grid, cfg, xp, cdtype)
    if tuple(psi.shape) not in (tuple(grid.shape), (2, *grid.shape)):
        raise ValueError(
            f"Initial condition '{cfg.type}' returned shape {tuple(psi.shape)}, "
            f"expected the grid shape {tuple(grid.shape)} or a two-component field"
        )
    return xp.asarray(psi, dtype=cdtype)
