"""Initial-condition factory helpers."""
from __future__ import annotations

from polarism.config.simulation_parameters import InitialConditionParameters
from polarism.initial_condition.builtin_initial_conditions import zero
from polarism.initial_condition.initial_condition_registry import available_initial_conditions


def create_initial_condition(grid, cfg: InitialConditionParameters, xp, cdtype):
    """Build the selected deterministic starting field.

    Returning None for the built-in "zero" preserves the caller's
    noise-only field. A registered override is evaluated normally.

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
        sqrt(1/um^2), or None for the built-in "zero".

    Raises
    ------
    TypeError
        If a factory returns a value without a shape.
    ValueError
        If a factory returns an incompatible shape or non-finite field;
        registry and factory validation errors propagate.
    """
    factory = available_initial_conditions.lookup(cfg.type)
    if cfg.type == "zero" and factory is zero:
        return None
    psi = factory(grid, cfg, xp, cdtype)
    if not hasattr(psi, "shape"):
        raise TypeError(f"Initial condition '{cfg.type}' must return an array with a shape")
    if tuple(psi.shape) not in (tuple(grid.shape), (2, *grid.shape)):
        raise ValueError(
            f"Initial condition '{cfg.type}' returned shape {tuple(psi.shape)}, "
            f"expected the grid shape {tuple(grid.shape)} or a two-component field"
        )
    field = xp.asarray(psi, dtype=cdtype)
    if not bool(xp.all(xp.isfinite(field))):
        raise ValueError(f"Initial condition '{cfg.type}' returned a non-finite field")
    return field
