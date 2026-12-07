"""Shared component registration and lookup."""
from __future__ import annotations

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

    _instances = []

    def __init__(self, kind: str) -> None:
        """Create an empty mapping with a category for diagnostics.

        Parameters
        ----------
        kind : str
            Component category used in warnings and unknown-key errors.
        """
        super().__init__()
        self.kind = kind
        self._instances.append(self)

    def register(self, name: str, *, override: bool = False) -> Callable[[T], T]:
        """Return a decorator that registers an implementation.

        Parameters
        ----------
        name : str
            Key under which the component implementation is registered.
        override : bool, optional
            Allow replacing a different implementation under the same name.

        Returns
        -------
        Callable[[T], T]
            Decorator returning the registered component unchanged.

        Raises
        ------
        ValueError
            If a different implementation already uses the name and
            ``override`` is False.
        """
        def decorator(component: T) -> T:
            existing = self.get(name)
            module = getattr(component, "__module__", None)
            qualname = getattr(component, "__qualname__", None)
            same_implementation = (
                existing is component or
                existing is not None and
                module is not None and qualname is not None and
                getattr(existing, "__module__", None) == module and
                getattr(existing, "__qualname__", None) == qualname
            )
            if existing is not None and not same_implementation and not override:
                raise ValueError(
                    f"{self.kind.title()} '{name}' is already registered to {existing!r}; "
                    "pass override=True to replace it."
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
