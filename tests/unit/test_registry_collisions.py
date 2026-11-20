"""Registration collisions and deliberate replacement."""

import pytest

from polarism.registry import Registry
from polarism.reservoir.reservoir_registry import available_reservoirs, register_reservoir


def test_builtin_name_collision_preserves_implementation() -> None:
    original = available_reservoirs["single"]

    with pytest.raises(ValueError, match="already registered"):
        @register_reservoir("single")
        class Replacement:
            pass

    assert available_reservoirs["single"] is original


def test_explicit_override_replaces_implementation() -> None:
    registry = Registry("example")

    class First:
        pass

    class Second:
        pass

    registry.register("item")(First)
    assert registry.register("item", override=True)(Second) is Second
    assert registry["item"] is Second


def test_reimported_implementation_is_idempotent() -> None:
    registry = Registry("example")
    first = type("Plugin", (), {"__module__": "test_plugin_module"})
    reimported = type("Plugin", (), {"__module__": "test_plugin_module"})

    registry.register("item")(first)
    registry.register("item")(reimported)

    assert registry["item"] is reimported
