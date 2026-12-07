"""Create a dimensionless spatial array from a registered profile."""
from __future__ import annotations

import numpy as np

from polarism.compute_engine import compute_engine
from polarism.profiles.profile_registry import available_profiles


def validate_profile_spec(spec: dict, ndim: int) -> None:
    """Validate a registered spatial profile specification.

    Parameters
    ----------
    spec : dict
        Mapping with string type; optional finite amplitude (dimensionless)
        and x0/y0 shifts in um; remaining keys depend on the factory.
    ndim : int
        Spatial dimension, 1 or 2.

    Raises
    ------
    ValueError
        If the type, keys, values, or dimension are invalid; registered
        factory validation errors propagate.
    """
    from polarism.config.validation import _number

    if not isinstance(spec, dict) or not isinstance(spec.get("type"), str):
        raise ValueError("profile.type is required and must be a string")
    factory = available_profiles.lookup(spec["type"])
    unknown = set(spec) - {"type", "amplitude", "x0", "y0"} - set(factory.params)
    if unknown:
        raise ValueError(f"Unknown profile key(s): {sorted(unknown)}")
    for key in ("amplitude", "x0", "y0"):
        value = spec.get(key, 1.0 if key == "amplitude" else 0.0)
        _number(f"profile.{key}", value)
    if spec["type"] in {"ring", "lattice"} and ndim != 2:
        raise ValueError(f"profile.type={spec['type']!r} requires a 2D grid")
    validator = getattr(factory, "validate", None)
    if validator is not None:
        validator(spec, ndim)


def create_profile(spec: dict, grid):
    """Evaluate and scale a validated spatial multiplier.

    Parameters
    ----------
    spec : dict
        Registered profile spec, with optional dimensionless amplitude.
    grid : SimulationGrid
        Mesh of shape (nx,) or (ny, nx), coordinates in um.

    Returns
    -------
    ndarray
        Finite real dimensionless array of grid.shape on the active backend.

    Raises
    ------
    ValueError
        If validation fails or a factory returns a wrong shape, complex
        values, or nonfinite values.
    """
    validate_profile_spec(spec, grid.ndim)
    xp = compute_engine.xp
    params = {**spec, "x0": spec.get("x0", 0.0), "y0": spec.get("y0", 0.0)}
    result = xp.asarray(available_profiles.lookup(spec["type"])(grid, params, xp))
    if result.shape != grid.shape:
        raise ValueError(f"Profile returned shape {result.shape}, expected {grid.shape}")
    if result.dtype.kind != "f":
        if result.dtype.kind not in "iu":
            raise ValueError("Profile must return a real array")
        result = result.astype(xp.float64)
    if not bool(xp.all(xp.isfinite(result))):
        raise ValueError("Profile must contain only finite values")
    with np.errstate(over="ignore"):
        scaled = result * spec.get("amplitude", 1.0)
    if not bool(xp.all(xp.isfinite(scaled))):
        raise ValueError("Scaled profile must contain only finite values")
    return scaled
