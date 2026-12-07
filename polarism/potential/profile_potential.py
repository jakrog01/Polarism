"""Potential made from a registered spatial profile."""
from __future__ import annotations

from polarism.potential.potential_registry import register_potential
from polarism.profiles import create_profile


@register_potential("profile")
def profile_potential(X, Y, cfg, grid=None):
    """Return a profile whose amplitude is measured in meV.

    Uses the configured model and grid state.

    Parameters
    ----------
    X : object
        X coordinates in um, shape (nx,) or (ny, nx).
    Y : object
        Y coordinates in um; shape matches X, with zeros allowed in 1D.
    cfg : object
        Configuration values for this grid or potential.
    grid : object
        Simulation grid with spatial axes (nx,) or (ny, nx), coordinates in um.

    Returns
    -------
    array_like
        Registered profile in meV, shape grid.shape.

    Raises
    ------
    ValueError
        If grid is omitted."""
    if grid is None:
        raise ValueError("Profile potential requires a simulation grid")
    return create_profile(cfg.profile, grid)
