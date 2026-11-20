"""Solver registry helpers."""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from polarism.registry import Registry

if TYPE_CHECKING:
    from polarism.solver.abstract_solver import AbstractSolver

available_solvers: Registry[type[AbstractSolver]] = Registry("solver")


def register_solver(name: str) -> Callable[[type[AbstractSolver]], type[AbstractSolver]]:
    """Build a decorator for a named solver implementation.

    Parameters
    ----------
    name : str
        Unique key accepted as ``solver.method``.

    Returns
    -------
    callable
        Decorator that registers and returns the solver class.
    """
    return available_solvers.register(name)
