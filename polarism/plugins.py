"""User plugin discovery from a local ``polarism_plugins`` folder."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

from polarism.registry import Registry

PLUGIN_PACKAGE = "polarism_plugins"
PLUGIN_API = 2


def load_plugins(root: str | Path | None = None) -> list[str]:
    """Import every module under ``<root>/polarism_plugins`` and return their names.

    Plugin modules register their components with the usual registry
    decorators (``register_laser``, ``register_potential``, ...) on import.
    ``root`` defaults to the current working directory.

    Parameters
    ----------
    root : str or pathlib.Path or None
        Directory containing ``polarism_plugins``; None uses the current
        working directory.

    Returns
    -------
    list[str]
        Imported dotted module names in sorted path order.

    Raises
    ------
    RuntimeError
        Raised when a plugin declares an incompatible ``POLARISM_PLUGIN_API``
        or a module name was already imported from another root.
    """
    root = Path.cwd() if root is None else Path(root)
    root = root.resolve()
    if not (root / PLUGIN_PACKAGE).is_dir():
        return []

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    loaded = []
    for path in sorted((root / PLUGIN_PACKAGE).rglob("*.py")):
        parts = path.relative_to(root).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        name = ".".join(parts)
        cached = sys.modules.get(name)
        if cached is not None:
            origin = getattr(cached, "__file__", None)
            if origin is not None and Path(origin).resolve() != path.resolve():
                raise RuntimeError(
                    f"Plugin module {name!r} is already loaded from {origin}; "
                    f"cannot load the same module name from {path}."
                )
        registries = {id(registry): (registry, dict(registry)) for registry in Registry._instances}
        modules_before = set(sys.modules)
        try:
            module = importlib.import_module(name)
            declared = getattr(module, "POLARISM_PLUGIN_API", None)
            if declared is not None and declared != PLUGIN_API:
                raise RuntimeError(
                    f"Plugin module {name!r} declares POLARISM_PLUGIN_API={declared}; "
                    f"this version requires {PLUGIN_API}."
                )
        except Exception:
            for registry, snapshot in registries.values():
                registry.clear()
                registry.update(snapshot)
            for module_name in sorted(set(sys.modules) - modules_before, reverse=True):
                if module_name == PLUGIN_PACKAGE or module_name.startswith(f"{PLUGIN_PACKAGE}."):
                    parent_name, _, child_name = module_name.rpartition(".")
                    parent = sys.modules.get(parent_name)
                    if parent is not None and getattr(parent, child_name, None) is sys.modules[module_name]:
                        delattr(parent, child_name)
                    del sys.modules[module_name]
            raise
        loaded.append(name)
    return loaded
