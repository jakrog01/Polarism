"""Laser interfaces."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Union

import numpy as np

from polarism.compute_engine import compute_engine
from polarism.config.dtype_utils import real_dtype
from polarism.config.simulation_parameters import LaserParameters

if TYPE_CHECKING:
    import cupy as cp
    import numpy as np


class AbstractLaser(ABC):
    """Define the contract for a delayed, separable laser pump.

    Concrete classes supply spatial and temporal profiles. The field is
    power_coefficient(t) times the cached spatial envelope; it is zero
    before delay.

    Attributes
    ----------
    P0 : float
        Source amplitude or pulse energy, according to power_definition.
    x0, y0 : float
        Spatial center in um.
    delay : float
        Start time in ps.
    power_definition : str
        peak_amplitude, or pulse_energy where a subclass supports it.
    P : numpy.ndarray or cupy.ndarray
        Most recently evaluated pump field on the spatial grid.
    """
    time_independent = False
    P0: float
    x0: float
    y0: float
    P: Union[np.ndarray, cp.ndarray]

    def __init__(
        self,
        laser_config: LaserParameters,
        X: np.ndarray,
        Y: np.ndarray,
        precision: str = "double",
    ):
        """Set up the shared laser state.

        Parameters
        ----------
        laser_config : LaserParameters
            Laser profile, amplitude, width, delay in ps, and power_definition.
        X : np.ndarray
            X coordinates in um, shape (nx,) or (ny, nx).
        Y : np.ndarray
            Y coordinates in um; shape matches X, with zeros allowed in 1D.
        precision : str
            Floating precision, single or double."""
        self.xp = compute_engine.xp
        self._real_dtype = real_dtype(self.xp, precision)
        self.laser_type = laser_config.laser_type
        self.power_definition = getattr(laser_config, "power_definition", "peak_amplitude")
        self.P0 = laser_config.P0
        self.x0 = laser_config.x0
        self.y0 = laser_config.y0
        self.delay = laser_config.delay
        self._zero_power = self.xp.zeros(X.shape, dtype=self._real_dtype)
        self.P = self._zero_power

    def _finalize_spatial_envelope(
        self,
        X: Union[np.ndarray, cp.ndarray],
        Y: Union[np.ndarray, cp.ndarray],
    ) -> None:
        """Precompute and cache the static spatial envelope.

        Must be called at the end of each concrete subclass __init__,
        after all subclass-specific parameters have been set.
        """
        self._spatial_envelope = self._P_space(X, Y).astype(self._real_dtype, copy=False)

    @abstractmethod
    def _amplitude(self, t: float) -> Union[np.ndarray, cp.ndarray]:
        """Return the base laser amplitude at time t."""
        raise NotImplementedError

    @abstractmethod
    def _P_space(
        self, X: Union[np.ndarray, cp.ndarray], Y: Union[np.ndarray, cp.ndarray]
    ) -> Union[np.ndarray, cp.ndarray]:
        """Return the spatial pump profile."""
        raise NotImplementedError

    @abstractmethod
    def _P_time(self, t: float) -> Union[np.ndarray, cp.ndarray]:
        """Return the time profile of the pump."""
        raise NotImplementedError

    def power_coefficient(self, t: float) -> float:
        """Return the scalar time coefficient of the cached spatial envelope.

        Parameters
        ----------
        t : float
            Evaluation time in ps.

        Returns
        -------
        float
            Delayed time coefficient multiplying the spatial envelope."""
        if t < self.delay:
            return 0.0
        t_eff = t - self.delay
        return self._amplitude(t_eff) * self._P_time(t_eff)

    @classmethod
    def batch_power_coefficient(cls, lasers, times):
        """Return one power coefficient per time and laser.

        Parameters
        ----------
        lasers : object
            Laser sequence, one per coefficient column.
        times : object
            Evaluation times in ps.

        Returns
        -------
        numpy.ndarray
            Coefficient matrix of shape (len(times), len(lasers))."""
        return np.asarray([[laser.power_coefficient(t) for laser in lasers]
                           for t in times]).reshape(len(times), len(lasers))

    def get_power(
        self,
        X: Union[np.ndarray, cp.ndarray],
        Y: Union[np.ndarray, cp.ndarray],
        t: float,
    ) -> Union[np.ndarray, cp.ndarray]:
        """Return the full pump field at time t; callers must treat it as read-only.

        Parameters
        ----------
        X : Union[np.ndarray, cp.ndarray]
            Coordinate array supplied by the caller; the cached envelope is used.
        Y : numpy.ndarray or cupy.ndarray
            Coordinate array supplied by the caller; the cached envelope is used.
        t : float
            Evaluation time in ps.

        Returns
        -------
        array_like
            Pump rate field of shape X.shape."""
        coeff = self.power_coefficient(t)
        if coeff == 0:
            self.P = self._zero_power
            return self.P
        self.P = self._spatial_envelope * self.xp.asarray(coeff, dtype=self._real_dtype)
        return self.P


class ConstantLaser(AbstractLaser):
    """Share the delayed constant coefficient of continuous built-in lasers."""

    @classmethod
    def batch_power_coefficient(cls, lasers, times):
        """Return delayed constant coefficients with time and laser axes."""
        times = np.asarray(times)[:, None]
        power = np.asarray([laser.P0 for laser in lasers])[None, :]
        delay = np.asarray([laser.delay for laser in lasers])[None, :]
        return np.broadcast_to(np.where(times < delay, 0.0, power),
                               (len(times), len(lasers))).copy()
