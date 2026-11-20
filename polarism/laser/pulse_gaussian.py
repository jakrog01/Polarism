"""Pulsed Gaussian laser model."""
from __future__ import annotations

import math
import numpy as np
from typing import TYPE_CHECKING, Union

from polarism.config.simulation_parameters import LaserParameters
from polarism.laser.abstract_laser import AbstractLaser
from polarism.laser.laser_registry import register_laser

if TYPE_CHECKING:
    import numpy as np
    import cupy as cp

_VALID_POWER_DEFINITIONS = frozenset({"peak_amplitude", "pulse_energy"})


@register_laser("pulse-gaussian")
class PulseGaussian(AbstractLaser):
    """Use spatial and temporal Gaussian pulse profiles.

    The spatial factor is exp(-r^2/(2*sigma_space^2)). Each temporal
    factor is exp(-offset^2/(2*sigma_time^2)) within cutoff_sigma widths.
    peak_amplitude uses P0 as the first pulse peak coefficient;
    pulse_energy normalizes by spatial and truncated temporal integrals.

    Attributes
    ----------
    sigma_space : float
        Gaussian spatial width in um.
    sigma_time, pulse_separation : float
        Temporal width and pulse spacing in ps.
    P0, Pmax : float
        First and capped later pulse amplitudes or energies.
    n_pulses : int
        Positive pulse limit; nonpositive values permit unlimited pulses.
    power_definition : str
        peak_amplitude or pulse_energy.
    spatial_integral, temporal_integral : float or None
        Normalizations used only in pulse_energy mode.
    """
    sigma_space: float
    Pmax: float
    sigma_time: float
    P0: float
    pulse_separation: float
    cutoff_sigma: float
    n_pulses: int
    power_definition: str
    spatial_integral: float | None
    temporal_integral: float | None

    @classmethod
    def batch_power_coefficient(cls, lasers, times):
        """Describe the batch power coefficient operation.

        Uses the configured model and grid state.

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
        times = np.asarray(times, dtype=float)[:, None]
        def parameter(name):
            return np.asarray([getattr(laser, name) for laser in lasers])[None, :]
        effective = times - parameter("delay")
        separation = parameter("pulse_separation")
        phase = parameter("phase")
        index = np.maximum(0, np.rint((effective - phase) / separation)).astype(int)
        pulses = parameter("n_pulses")
        active = (times >= parameter("delay")) & ((pulses <= 0) | (index < pulses))
        sigma = parameter("sigma_time")
        offset = effective - index * separation - phase
        active &= np.abs(offset) <= parameter("cutoff_sigma") * sigma
        amplitude = np.minimum(parameter("P0") + index *
                               (parameter("Pmax") - parameter("P0")), parameter("Pmax"))
        temporal = np.exp(-0.5 * (offset / sigma) ** 2)
        definitions = np.asarray([laser.power_definition == "pulse_energy"
                                  for laser in lasers])[None, :]
        integral = np.asarray([laser.temporal_integral or 1.0
                               for laser in lasers])[None, :]
        return np.where(active, amplitude * temporal /
                        np.where(definitions, integral, 1.0), 0.0)

    def __init__(self, laser_config: LaserParameters, X: Union[np.ndarray, cp.ndarray], Y: Union[np.ndarray, cp.ndarray], precision: str = "double"):
        """Set up the pulse gaussian.

        Uses the configured model and grid state.

        Parameters
        ----------
        laser_config : LaserParameters
            Laser profile, amplitude, width, delay in ps, and power_definition.
        X : numpy.ndarray or cupy.ndarray
            X coordinates in um, shape (nx,) or (ny, nx).
        Y : numpy.ndarray or cupy.ndarray
            Y coordinates in um; shape matches X, with zeros allowed in 1D.
        precision : str
            Floating precision, single or double.

        Raises
        ------
        ValueError
            If power_definition or pulse-energy normalization is invalid."""
        super().__init__(laser_config, X, Y, precision)
        self.sigma_space = laser_config.sigma_space
        self.Pmax = laser_config.Pmax
        self.sigma_time = laser_config.sigma_time
        self.pulse_separation = laser_config.pulse_separation
        self.P0 = laser_config.P0
        self.cutoff_sigma = laser_config.cutoff_sigma
        self.n_pulses = laser_config.n_pulses
        self.phase = self.cutoff_sigma * self.sigma_time
        self.power_definition = getattr(laser_config, "power_definition", "peak_amplitude")
        if self.power_definition not in _VALID_POWER_DEFINITIONS:
            raise ValueError(
                f"power_definition={self.power_definition!r} is not valid; "
                f"must be one of {sorted(_VALID_POWER_DEFINITIONS)}"
            )

        if self.power_definition == "pulse_energy":
            dx = float(X[0, 1] - X[0, 0]) if X.shape[1] > 1 else 1.0
            dy = float(Y[1, 0] - Y[0, 0]) if Y.shape[0] > 1 else 1.0
            raw_space = self._P_space(X, Y).astype(self._real_dtype, copy=False)
            self.spatial_integral = float(self.xp.sum(raw_space)) * dx * dy
            self.temporal_integral = (
                math.sqrt(2.0 * math.pi) * self.sigma_time
                * math.erf(self.cutoff_sigma / math.sqrt(2.0))
            )
            if not (math.isfinite(self.spatial_integral) and self.spatial_integral > 0):
                raise ValueError(
                    f"spatial_integral={self.spatial_integral} must be finite and positive; "
                    "check grid dimensions and sigma_space"
                )
            if not (math.isfinite(self.temporal_integral) and self.temporal_integral > 0):
                raise ValueError(
                    f"temporal_integral={self.temporal_integral} must be finite and positive; "
                    "check sigma_time and cutoff_sigma"
                )
            self._spatial_envelope = raw_space / self.spatial_integral
        else:
            self.spatial_integral = None
            self.temporal_integral = None
            self._finalize_spatial_envelope(X, Y)

    def _pulse_index(self, t: float) -> int:
        return max(0, round((t - self.phase) / self.pulse_separation))

    def _amplitude(self, t: float) -> float:
        """Return the base laser amplitude at time t."""
        n = self._pulse_index(t)
        if self.n_pulses > 0 and n >= self.n_pulses:
            return 0.0
        return min(self.P0 + n * (self.Pmax - self.P0), self.Pmax)

    def _P_space(self, X: Union[np.ndarray, cp.ndarray], Y: Union[np.ndarray, cp.ndarray]) -> Union[np.ndarray, cp.ndarray]:
        """Return the unnormalized spatial Gaussian profile."""
        r2 = (X - self.x0) ** 2 + (Y - self.y0) ** 2
        return self.xp.exp(-0.5 * r2 / self.sigma_space**2)

    def _P_time(self, t: float) -> float:
        """Return the temporal pump envelope at time t.

        In peak_amplitude mode returns the raw Gaussian value in [0, 1].
        In pulse_energy mode returns the value divided by the temporal
        integral so that integrating over one pulse gives unity.
        """
        n = self._pulse_index(t)
        if self.n_pulses > 0 and n >= self.n_pulses:
            return 0.0
        dt = t - n * self.pulse_separation - self.phase
        if abs(dt) > self.cutoff_sigma * self.sigma_time:
            return 0.0
        raw = math.exp(-0.5 * (dt / self.sigma_time) ** 2)
        if self.power_definition == "pulse_energy":
            return raw / self.temporal_integral
        return raw

    @property
    def peak_amplitude_at_center(self) -> float:
        """Peak source density at the Gaussian center for the first pulse.

        Uses the configured model and grid state.

        Returns
        -------
        float
            First-pulse peak source density at the center."""
        if self.power_definition == "pulse_energy":
            return self.P0 / (self.spatial_integral * self.temporal_integral)
        return self.P0
