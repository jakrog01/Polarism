"""GPU-accelerated false-color frame rendering for online animation.

All functions accept either NumPy or CuPy arrays via the ``xp`` argument."""
from __future__ import annotations

from typing import Any

import numpy as np


def build_lut(xp: Any, cmap_name: str) -> Any:
    """Build a 256×3 uint8 LUT on the active compute backend.

    Parameters
    ----------
    xp : Any
        module; NumPy or CuPy array backend.
    cmap_name : str
        str; registered Matplotlib colormap name.

    Returns
    -------
    array
        backend uint8 RGB lookup table with shape (256, 3).

    Raises
    ------
    RuntimeError
        If matplotlib is unavailable."""
    try:
        from matplotlib import colormaps
    except ImportError:
        raise RuntimeError("matplotlib is required for colormap LUT generation")
    cmap = colormaps[cmap_name]
    lut_cpu = np.uint8(cmap(np.linspace(0.0, 1.0, 256))[:, :3] * 255)
    return xp.asarray(lut_cpu)


def normalize_to_uint8(
    xp: Any,
    arr: Any,
    vmin: float,
    vmax: float,
) -> Any:
    """Map float array linearly to [0, 255] uint8.

    Parameters
    ----------
    xp : Any
        module; NumPy or CuPy array backend.
    arr : Any
        array; real panel values with shape (height, width).
    vmin : float
        float; lower clipping bound in input units.
    vmax : float
        float; upper clipping bound in input units.

    Returns
    -------
    array
        uint8 intensities with the input shape and values from 0 to 255."""
    span = max(vmax - vmin, 1e-30)
    finite_arr = xp.nan_to_num(arr, nan=vmin, posinf=vmax, neginf=vmin)
    arr_norm = (xp.clip(finite_arr, vmin, vmax) - vmin) / span
    return xp.clip(arr_norm * 255.0, 0.0, 255.0).astype(xp.uint8)


def pad_even(xp: Any, frame: Any) -> Any:
    """Pad frame height and width to even numbers (required by most encoders).

    Parameters
    ----------
    xp : Any
        module; NumPy or CuPy array backend.
    frame : Any
        array; RGB uint8 pixels with shape (height, width, 3).

    Returns
    -------
    array
        uint8 RGB frame with even height and width."""
    h, w = frame.shape[:2]
    ph = h + (h % 2)
    pw = w + (w % 2)
    if ph == h and pw == w:
        return frame
    padded = xp.zeros((ph, pw, 3), dtype=xp.uint8)
    padded[:h, :w] = frame
    return padded


def render_panels(
    xp: Any,
    transformed: list[Any],
    luts: list[Any],
    vmins: list[float],
    vmaxs: list[float],
    title_strip: Any | None = None,
) -> Any:
    """Normalize, colormap, and tile panels into a single uint8 RGB frame.

    Parameters
    ----------
    xp : Any
        module; NumPy or CuPy array backend.
    transformed : list[Any]
        list of arrays; two-dimensional panel values in display order.
    luts : list[Any]
        list of arrays; per-panel uint8 lookup tables of shape (256, 3).
    vmins : list[float]
        list of float; lower clipping bounds per panel.
    vmaxs : list[float]
        list of float; upper clipping bounds per panel.
    title_strip : Any | None
        array or None; RGB uint8 strip placed above the panels.

    Returns
    -------
    array
        even-sized uint8 RGB frame formed by horizontal panel tiling."""
    panels = []
    for i, arr in enumerate(transformed):
        indices = normalize_to_uint8(xp, arr, vmins[i], vmaxs[i])
        panels.append(luts[i][indices])
    frame = xp.concatenate(panels, axis=1)
    if title_strip is not None:
        frame = xp.concatenate((title_strip, frame), axis=0)
    return pad_even(xp, frame)
