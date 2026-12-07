import numpy as np

from polarism.laser import register_laser
from polarism.laser.abstract_laser import AbstractLaser


@register_laser("example-ring")
class RingLaser(AbstractLaser):
    """Continuous Gaussian ring pump.

    The ring radius comes from ``laser.extra["ring_radius"]`` and its width from
    ``laser.sigma_space``. The profile peaks at ``P0`` on the ring, so the total
    power grows with the radius. The ring is centred on ``(x0, y0)``.
    """

    def __init__(self, laser_config, X, Y, precision="double"):
        """Prepare a continuous Gaussian annular pump.

        Parameters
        ----------
        laser_config : LaserParameters
            Pump settings with positive extra["ring_radius"] and
            sigma_space in um, and P0 in density per ps.
        X : ndarray
            x coordinates in um, shape (ny, nx).
        Y : ndarray
            y coordinates in um, shape (ny, nx).
        precision : str, default "double"
            "single" or "double" pump precision.

        Raises
        ------
        KeyError
            If extra["ring_radius"] is missing (propagated from the dict lookup).
        ValueError
            If ring_radius or sigma_space is nonfinite or nonpositive.
        """
        super().__init__(laser_config, X, Y, precision)
        self.radius = float(laser_config.extra["ring_radius"])
        if not np.isfinite(self.radius) or self.radius <= 0.0:
            raise ValueError(f"ring_radius must be finite and positive, got {self.radius}")
        self.width = laser_config.sigma_space
        if not np.isfinite(self.width) or self.width <= 0.0:
            raise ValueError(f"sigma_space must be finite and positive, got {self.width}")
        self._finalize_spatial_envelope(X, Y)

    def _distance(self, X, Y):
        return self.xp.sqrt((X - self.x0) ** 2 + (Y - self.y0) ** 2)

    def _amplitude(self, t):
        return self.P0

    def _P_space(self, X, Y):
        return self.xp.exp(-0.5 * ((self._distance(X, Y) - self.radius) / self.width) ** 2)

    def _P_time(self, t):
        return 1.0

POLARISM_PLUGIN_API = 2
