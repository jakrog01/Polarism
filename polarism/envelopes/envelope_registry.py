"""Registration of scalar temporal envelopes."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from polarism.registry import Registry

EnvelopeFactory = Callable[[dict[str, Any]], Callable[[float], float]]
available_envelopes: Registry[EnvelopeFactory] = Registry("envelope")


def register_envelope(name: str, *, params: tuple[str, ...] = ()):
    """Create a decorator for a temporal envelope factory.

    Parameters
    ----------
    name : str
        Unique registry name used as spec.type.
    params : tuple[str, ...], default ()
        Additional accepted spec keys.

    Returns
    -------
    callable
        Decorator registering a factory from a spec to a time callable.
    """
    def decorator(factory: EnvelopeFactory) -> EnvelopeFactory:
        factory.params = tuple(params)
        return available_envelopes.register(name)(factory)
    return decorator
