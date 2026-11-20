"""Solver factory helpers."""
from __future__ import annotations

from polarism.solver.solver_registry import available_solvers


def create_solver(config, grid, model):
    """Instantiate the solver selected in the simulation configuration.

    Parameters
    ----------
    config : SimulationConfig
        Configuration whose ``solver.method`` is a registered key.
    grid : Grid
        Spatial grid passed to the solver constructor.
    model : Model
        Physics model and reservoir passed to the constructor.

    Returns
    -------
    AbstractSolver
        Solver instance for the configured method.
    """
    return available_solvers.lookup(config.solver.method)(config, grid, model)
