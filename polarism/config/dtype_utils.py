"""Dtype helpers for precision-aware array allocation."""
from __future__ import annotations

from typing import Any


def real_dtype(xp: Any, precision: str) -> Any:
    """Choose the backend's real floating dtype.

    Parameters
    ----------
    xp : module
        NumPy or CuPy backend exposing float32 and float64.
    precision : str
        "single" selects float32; any other value selects float64.

    Returns
    -------
    dtype
        Backend real dtype; no physical units or array shape.
    """
    return xp.float32 if precision == "single" else xp.float64


def complex_dtype(xp: Any, precision: str) -> Any:
    """Choose the backend's complex floating dtype.

    Parameters
    ----------
    xp : module
        NumPy or CuPy backend exposing complex64 and complex128.
    precision : str
        "single" selects complex64; any other value selects complex128.

    Returns
    -------
    dtype
        Backend complex dtype; no physical units or array shape.
    """
    return xp.complex64 if precision == "single" else xp.complex128
