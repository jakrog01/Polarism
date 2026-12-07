"""Continuous exponential laser model."""
from __future__ import annotations

from typing import TYPE_CHECKING, Union

from polarism.config.simulation_parameters import LaserParameters
from polarism.laser.abstract_laser import ConstantLaser
from polarism.laser.laser_registry import register_laser

if TYPE_CHECKING:
    import cupy as cp
    import numpy as np


@register_laser("continuous-exp")
class ContinuousExponentialPump(ConstantLaser):
    """Use a delayed exponential spatial pump.

    For t >= delay the field is P0*exp(-r/sigma_space^2), where r is
    distance from (x0, y0) in um; it is zero before delay.

    Attributes
    ----------
    w : float
        sigma_space parameter used through its square in the exponent.
    P : numpy.ndarray or cupy.ndarray
        Last evaluated pump field.
    """
    time_independent = True

    w: float

    def __init__(
        self,
        laser_config: LaserParameters,
        X: Union[np.ndarray, cp.ndarray],
        Y: Union[np.ndarray, cp.ndarray],
        precision: str = "double",
    ):
        """Set up the continuous exponential pump.

        Parameters
        ----------
        laser_config : LaserParameters
            Laser profile, amplitude, width, delay in ps, and power_definition.
        X : numpy.ndarray or cupy.ndarray
            X coordinates in um, shape (nx,) or (ny, nx).
        Y : numpy.ndarray or cupy.ndarray
            Y coordinates in um; shape matches X, with zeros allowed in 1D.
        precision : str
            Floating precision, single or double."""
        super().__init__(laser_config, X, Y, precision)
        self.w = laser_config.sigma_space
        self._finalize_spatial_envelope(X, Y)

    def _amplitude(self, t: float) -> float:
        """Return the base laser amplitude at time t."""
        return self.P0

    def _P_space(
        self,
        X: Union[np.ndarray, cp.ndarray],
        Y: Union[np.ndarray, cp.ndarray],
    ) -> Union[np.ndarray, cp.ndarray]:
        """Return ``exp(-r / sigma_space**2)`` with squared-scale decay length.

        ``sigma_space`` is a length scale whose square sets the 1/e decay
        length; this differs from ``continuous-gaussian``, where
        ``sigma_space`` sets the Gaussian width directly.
        """
        r2 = (X - self.x0) ** 2 + (Y - self.y0) ** 2
        r = self.xp.sqrt(r2)
        return self.xp.exp(-r / (self.w**2))

    def _P_time(self, t: float) -> float:
        """Return the time profile of the pump."""
        return 1.0
