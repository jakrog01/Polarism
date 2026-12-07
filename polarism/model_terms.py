"""Open registry of extra terms added to the condensate equation."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar

from polarism.registry import Registry

available_terms: Registry[type["Term"]] = Registry("term")


@dataclass(frozen=True)
class CudaSnippet:
    """Describe a CUDA coefficient expression and its kernel bindings.

    Attributes
    ----------
    expression : str
        CUDA source expression for a local real coefficient.
    arguments : tuple[tuple[str, str] | tuple[str, str, str], ...]
        Type/name pairs, optionally with layout "shared", "batched", or
        "raw"; default empty tuple.
    """

    expression: str
    arguments: tuple[tuple[str, str] | tuple[str, str, str], ...] = ()

    def __post_init__(self):
        for argument in self.arguments:
            if len(argument) not in (2, 3):
                raise ValueError("CUDA argument must have type, name, and optional layout")
            if len(argument) == 3 and argument[2] not in ("shared", "batched", "raw"):
                raise ValueError("CUDA array layout must be shared, batched, or raw")


def register_term(name: str) -> Callable[[type["Term"]], type["Term"]]:
    """Create a registration decorator for a condensate term.

    Parameters
    ----------
    name : str
        Unique name used in the configuration terms mapping.

    Returns
    -------
    callable
        Decorator accepting and returning a Term subclass.
    """
    return available_terms.register(name)


class Term(ABC):
    """Contribute a real coefficient to the condensate equation.

    An ``"energy"`` term adds ``(-i/hbar) * E * psi`` to ``d psi / dt`` and a
    ``"rate"`` term adds ``G * psi``. ``coefficient`` returns the real array
    ``E`` or ``G`` evaluated from the current stage values.

    Attributes
    ----------
    category : str
        "energy" for a meV coefficient or "rate" for a 1/ps coefficient.
    cuda : CudaSnippet or None
        Optional CUDA implementation description; default None.
    params : dict
        Configured term parameters.
    grid : SimulationGrid
        Spatial mesh, with x as the last array axis.
    physics : PhysicsConstants or BatchPhysics
        Model coefficients, including optional per-member values.
    """

    category: ClassVar[str]
    cuda: ClassVar[CudaSnippet | None] = None

    def __init__(self, params, grid, physics):
        """Bind a configured term to the mesh and physics constants.

        Parameters
        ----------
        params : dict
            Term-specific parameter values and physical units.
        grid : SimulationGrid
            Spatial mesh with shape (nx,) or (ny, nx).
        physics : PhysicsConstants or BatchPhysics
            Scalar or batched model coefficients.

        Raises
        ------
        ValueError
            If category is neither "energy" nor "rate".
        """
        category = getattr(type(self), "category", None)
        if category not in ("energy", "rate"):
            raise ValueError(f"Term category must be 'energy' or 'rate', got {category!r}")
        self.params = params
        self.grid = grid
        self.physics = physics

    def cuda_values(self):
        """Expose configured values for CUDA kernel binding.

        Returns
        -------
        dict
            Parameter names to values in each parameter's configured units.
        """
        return self.params

    @abstractmethod
    def coefficient(self, field, reservoir, reservoir_fields, t):
        """Evaluate the term's local real coefficient at a solver stage.

        Parameters
        ----------
        field : ndarray
            Condensate field, shape (batch, component, nx) or
            (batch, component, ny, nx), in sqrt(1/um^2).
        reservoir : AbstractReservoir
            Reservoir model providing density access.
        reservoir_fields : tuple[ndarray, ...]
            Current reservoir stage fields, each with canonical spatial axes.
        t : float
            Stage time in ps.

        Returns
        -------
        ndarray
            Real coefficient broadcastable to field, in meV for an energy
            term or 1/ps for a rate term.

        Raises
        ------
        NotImplementedError
            The abstract base has no coefficient implementation.
        """
        raise NotImplementedError
