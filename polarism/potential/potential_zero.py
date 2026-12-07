"""Zero-potential helpers."""
from __future__ import annotations

from typing import TYPE_CHECKING, Union

import numpy as np

from polarism.compute_engine import compute_engine
from polarism.config.simulation_parameters import PotentialParameters
from polarism.potential.potential_registry import register_potential

if TYPE_CHECKING:
    import cupy as cp


@register_potential("zero")
def potential_zero(
    X: Union["np.ndarray", "cp.ndarray"],
    Y: Union["np.ndarray", "cp.ndarray"],
    cfg: PotentialParameters,
) -> Union["np.ndarray", "cp.ndarray"]:
    """Return a zero potential on the grid.

    Uses the configured model and grid state.

    Parameters
    ----------
    X : numpy.ndarray or cupy.ndarray
        X coordinates in um, shape (nx,) or (ny, nx).
    Y : numpy.ndarray or cupy.ndarray
        Y coordinates in um; shape matches X, with zeros allowed in 1D.
    cfg : PotentialParameters
        Configuration values for this grid or potential.

    Returns
    -------
    array_like
        Zero field in meV, shape X.shape."""
    return compute_engine.xp.zeros_like(X)
