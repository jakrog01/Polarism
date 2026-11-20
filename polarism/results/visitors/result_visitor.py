"""Base result visitor interfaces."""
from __future__ import annotations

from abc import ABC, abstractmethod


class ResultVisitor(ABC):
    """Define the interface for result visitors.

    Attributes
    ----------
    data_location : str
        Requested array location, 'cpu' or 'device'.
    fatal_on_error : bool
        Whether a visitor failure stops result processing.
    """

    data_location: str = "cpu"
    fatal_on_error: bool = True

    def needs(self, nodes: list) -> set[str]:
        """Return the set of node names this visitor requires.

        Override in subclasses to avoid computing unused nodes.

        Parameters
        ----------
        nodes : list[ResultNode]
            Result nodes in manager order, with save/expose flags and unit metadata.

        Returns
        -------
        set[str]
            Names whose values must be computed for this visitor.
        """
        return {n.name for n in nodes}

    @abstractmethod
    def visit_all(self, nodes: list, **context) -> None:
        """Visit all result nodes.

        Parameters
        ----------
        nodes : list[ResultNode]
            Result nodes in manager order, with save/expose flags and unit metadata.
        context : mapping
            Computed result values, time in ps, and optional scalar groups.

        Raises
        ------
        NotImplementedError
            Raised by the abstract implementation when a subclass has not
            supplied its own visitor method.
        """
        raise NotImplementedError
