"""Closed-interval simulation grids."""
from __future__ import annotations

from typing import TYPE_CHECKING, Union

from polarism.compute_engine import compute_engine
from polarism.grid.grid_registry import register_grid

if TYPE_CHECKING:
    import cupy as cp
    import numpy as np

    from polarism.config.simulation_parameters import GridParameters


@register_grid("closed-interval")
class ClosedIntervalGrid:
    """Store coordinates including both endpoints of a closed interval.

    Spatial finite differences mirror edge neighbors for zero-normal-
    gradient Neumann boundaries.

    Attributes
    ----------
    shape : tuple[int, ...]
        Spatial shape (nx,) or (ny, nx).
    X, Y : numpy.ndarray or cupy.ndarray
        Coordinates in um; Y exists in 2D.
    dx, dy : float
        Grid spacings in um; dy exists in 2D.
    kx, ky, KX, KY : numpy.ndarray or cupy.ndarray
        FFT frequency coordinates in 1/um, based on the node spacing.
        Their implied period is n times the spacing, not the interval
        length; y arrays exist in 2D.
    k_squared : numpy.ndarray or cupy.ndarray
        Squared FFT frequency magnitude in 1/um^2, not a closed-interval
        spectral eigenvalue.
    """
    boundary = "closed-interval"
    nx: int
    ny: int
    lx: float
    ly: float
    dx: float
    dy: float
    grid_type: str
    X: Union["np.ndarray", "cp.ndarray"]
    Y: Union["np.ndarray", "cp.ndarray"]
    kx: Union["np.ndarray", "cp.ndarray"]
    ky: Union["np.ndarray", "cp.ndarray"]
    KX: Union["np.ndarray", "cp.ndarray"]
    KY: Union["np.ndarray", "cp.ndarray"]
    k_squared: Union["np.ndarray", "cp.ndarray"]

    def __init__(self, cfg: GridParameters):
        """Set up one- or two-dimensional closed-interval coordinates.

        Parameters
        ----------
        cfg : GridParameters
            Grid dimensions, lengths, and registered type.

        Raises
        ------
        ValueError
            If nx < 2 or ny < 2 in 2D."""
        if cfg.nx < 2 or (cfg.ndim == 2 and cfg.ny < 2):
            raise ValueError(
                "ClosedIntervalGrid requires nx >= 2" if cfg.ndim == 1
                else "ClosedIntervalGrid requires nx >= 2 and ny >= 2 in 2D"
            )

        xp = compute_engine.xp

        self.ndim = cfg.ndim
        self.nx = cfg.nx
        self.lx = cfg.lx
        self.grid_type = cfg.grid_type

        self.dx = self.lx / (self.nx - 1)
        if self.ndim == 1:
            self.shape = (self.nx,)
            self.spacing = (self.dx,)
            self.lengths = (self.lx,)
            self.X = xp.linspace(-self.lx / 2, self.lx / 2, self.nx, dtype=xp.float64)
            self.kx = 2 * xp.pi * xp.fft.fftfreq(self.nx, d=self.dx)
            self.KX = self.kx
            self.k_squared = self.KX**2
            return

        self.ny = cfg.ny
        self.ly = cfg.ly
        self.dy = self.ly / (self.ny - 1)
        self.shape = (self.ny, self.nx)
        self.spacing = (self.dy, self.dx)
        self.lengths = (self.ly, self.lx)

        x = xp.linspace(-self.lx / 2, self.lx / 2, self.nx, dtype=xp.float64)
        y = xp.linspace(-self.ly / 2, self.ly / 2, self.ny, dtype=xp.float64)
        self.X, self.Y = xp.meshgrid(x, y, indexing="xy")

        self.kx = 2 * xp.pi * xp.fft.fftfreq(self.nx, d=self.dx)
        self.ky = 2 * xp.pi * xp.fft.fftfreq(self.ny, d=self.dy)
        self.KX, self.KY = xp.meshgrid(self.kx, self.ky, indexing="xy")
        self.k_squared = self.KX**2 + self.KY**2
