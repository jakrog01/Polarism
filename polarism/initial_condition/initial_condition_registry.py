"""Initial-condition registry helpers."""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Union

from polarism.config.simulation_parameters import InitialConditionParameters
from polarism.registry import Registry

if TYPE_CHECKING:
    import cupy as cp
    import numpy as np

    from polarism.grid.simulation_grid import SimulationGrid

Array = Union["np.ndarray", "cp.ndarray"]
InitialConditionFactory = Callable[["SimulationGrid", InitialConditionParameters, object, object], Array]

available_initial_conditions: Registry[InitialConditionFactory] = Registry("initial condition")


def register_initial_condition(name: str) -> Callable[[InitialConditionFactory], InitialConditionFactory]:
    """Create a registration decorator for a starting-field factory.

    Parameters
    ----------
    name : str
        Unique value used as initial_condition.type.

    Returns
    -------
    callable
        Decorator accepting a grid/cfg/xp/cdtype factory and returning it.
    """
    return available_initial_conditions.register(name)
