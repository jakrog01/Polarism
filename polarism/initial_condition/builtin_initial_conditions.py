"""Built-in deterministic initial conditions."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from polarism.initial_condition.initial_condition_registry import register_initial_condition


@register_initial_condition("zero")
def zero(grid, cfg, xp, cdtype):
    """Construct a zero condensate field on the mesh.

    Parameters
    ----------
    grid : SimulationGrid
        Spatial mesh with shape (nx,) or (ny, nx).
    cfg : InitialConditionParameters
        Initial-condition settings; no values are used here.
    xp : module
        NumPy or CuPy backend.
    cdtype : dtype
        Requested complex output dtype.

    Returns
    -------
    ndarray
        Zero complex field of grid.shape, in sqrt(1/um^2).
    """
    return xp.zeros(grid.shape, dtype=cdtype)


@register_initial_condition("plane-wave")
def plane_wave(grid, cfg, xp, cdtype):
    """Create a uniform-amplitude field with linear phase.

    The phase is kx*x + ky*y in 2D and kx*x in 1D.

    Parameters
    ----------
    grid : SimulationGrid
        Mesh coordinates in um, shape (nx,) or (ny, nx).
    cfg : InitialConditionParameters
        amplitude in sqrt(1/um^2), kx and ky in 1/um.
    xp : module
        NumPy or CuPy backend.
    cdtype : dtype
        Requested complex dtype; this factory does not cast to it.

    Returns
    -------
    ndarray
        Complex field of grid.shape in sqrt(1/um^2).
    """
    phase = cfg.kx * grid.X
    if grid.ndim == 2:
        phase = phase + cfg.ky * grid.Y
    return cfg.amplitude * xp.exp(1j * phase)


@register_initial_condition("vortex")
def vortex(grid, cfg, xp, cdtype):
    """Create a vortex with a hyperbolic-tangent core.

    The field is amplitude*tanh(r/core_width)*exp(i*charge*theta),
    centered at (x0, y0).

    Parameters
    ----------
    grid : SimulationGrid
        Two-dimensional mesh coordinates in um, shape (ny, nx).
    cfg : InitialConditionParameters
        Center x0/y0 and core_width in um, integer charge, and amplitude
        in sqrt(1/um^2).
    xp : module
        NumPy or CuPy backend.
    cdtype : dtype
        Requested complex dtype; this factory does not cast to it.

    Returns
    -------
    ndarray
        Complex vortex field of shape (ny, nx) in sqrt(1/um^2).
    """
    dx = grid.X - cfg.x0
    dy = grid.Y - cfg.y0
    radius = xp.hypot(dx, dy)
    return (cfg.amplitude * xp.tanh(radius / cfg.core_width)
            * xp.exp(1j * cfg.charge * xp.arctan2(dy, dx)))


def _read_hdf5(path: Path, frame: int):
    """Read member zero from a results file or checkpoint v2.

    The frame index applies only to results files.
    """
    with h5py.File(path, "r") as h5:
        if h5.attrs.get("checkpoint_version") == 2:
            field = h5["field"]
            return field[0] if field.shape[1] == 2 else field[0, 0]
        if "fields/psi" not in h5:
            raise ValueError(
                f"initial_condition.path {str(path)!r} is neither a checkpoint v2 nor a "
                "results file with a saved psi field (set result.save_psi)"
            )
        dataset = h5["fields/psi"]
        dims = dataset.attrs.get("dims")
        if dims is None:
            raise ValueError(f"initial_condition.path {str(path)!r} has no 'dims' attribute on fields/psi")
        count = dataset.shape[0]
        if not -count <= frame < count:
            raise ValueError(
                f"initial_condition.frame={frame} is outside the {count} saved frames of {str(path)!r}"
            )
        index = frame if frame >= 0 else count + frame
        if "member" in dims:
            return dataset[index, 0] if dataset.shape[2] == 2 else dataset[index, 0, 0]
        return dataset[index] if dataset.shape[1] == 2 else dataset[index, 0]


@register_initial_condition("file")
def from_file(grid, cfg, xp, cdtype):
    """Load an existing condensate field without interpolation.

    Parameters
    ----------
    grid : SimulationGrid
        Target mesh of shape (nx,) or (ny, nx).
    cfg : InitialConditionParameters
        path to a .npy, .h5, or .hdf5 field and frame index for results.
    xp : module
        NumPy or CuPy destination backend.
    cdtype : dtype
        Destination complex dtype.

    Returns
    -------
    ndarray
        Complex field of grid.shape or (2, *grid.shape), in sqrt(1/um^2).

    Raises
    ------
    FileNotFoundError
        If the configured path does not exist.
    ValueError
        If the suffix, shape, contents, or frame are invalid.
    """
    path = Path(cfg.path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"initial_condition.path {str(path)!r} does not exist")
    if path.suffix == ".npy":
        psi = np.load(path)
    elif path.suffix in (".h5", ".hdf5"):
        try:
            psi = _read_hdf5(path, cfg.frame)
        except OSError as exc:
            raise ValueError(f"initial_condition.path {str(path)!r} is not a readable HDF5 file: {exc}") from exc
    else:
        raise ValueError(
            f"initial_condition.path {str(path)!r} must be a .npy, .h5 or .hdf5 file"
        )
    if tuple(psi.shape) not in (tuple(grid.shape), (2, *grid.shape)):
        raise ValueError(
            f"initial_condition.path {str(path)!r} holds a field of shape {tuple(psi.shape)}, "
            f"but the grid shape is {tuple(grid.shape)}; interpolation is not supported"
        )
    field = xp.asarray(psi, dtype=cdtype)
    if not bool(xp.all(xp.isfinite(field))):
        raise ValueError(f"initial_condition.path {str(path)!r} contains a non-finite field")
    return field
