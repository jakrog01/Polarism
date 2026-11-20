"""Shared component registration and lookup."""
from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


class Registry(dict[str, T]):
    """Map component names to implementations.

    Attributes
    ----------
    kind : str
        Component category used in diagnostics.
    """

    def __init__(self, kind: str) -> None:
        """Create an empty mapping with a category for diagnostics.

        Parameters
        ----------
        kind : str
            Component category used in warnings and unknown-key errors.
        """
        super().__init__()
        self.kind = kind

    def register(self, name: str) -> Callable[[T], T]:
        """Return a decorator that registers an implementation.

        Parameters
        ----------
    name : str
        Key under which the component implementation is registered.

        Returns
        -------
        Callable[[T], T]
            Decorator returning the registered component unchanged.
        """
        def decorator(component: T) -> T:
            existing = self.get(name)
            if existing is not None and existing is not component:
                warnings.warn(
                    f"{self.kind.title()} '{name}' is already registered; overriding {existing!r}.",
                    stacklevel=2,
                )
            self[name] = component
            return component

        return decorator

    def lookup(self, name: str) -> T:
        """Return a registered implementation or raise a uniform error.

        Parameters
        ----------
    name : str
        Key of the implementation to retrieve.

        Returns
        -------
        T
            Component stored under the requested name.

        Raises
        ------
    ValueError
        Raised when the key is absent; the message lists available keys.
        """
        try:
            return self[name]
        except KeyError as exc:
            raise ValueError(f"Unknown {self.kind} '{name}'. Available: {sorted(self)}") from exc
