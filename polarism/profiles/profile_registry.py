"""Registration and validation of spatial profile functions."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from polarism.registry import Registry

ProfileFactory = Callable[[object, dict[str, Any], object], object]
available_profiles: Registry[ProfileFactory] = Registry("profile")


def register_profile(name: str, *, params: tuple[str, ...] = ()):
    """Create a decorator for a spatial profile factory.

    Parameters
    ----------
    name : str
        Unique registry name used as profile.type.
    params : tuple[str, ...], default ()
        Extra accepted profile specification keys.

    Returns
    -------
    callable
        Decorator accepting and returning a grid/params/xp factory.
    """
    def decorator(factory: ProfileFactory) -> ProfileFactory:
        factory.params = tuple(params)
        return available_profiles.register(name)(factory)
    return decorator
