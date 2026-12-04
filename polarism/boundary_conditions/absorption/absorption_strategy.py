"""Boundary absorption interfaces and helpers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Union

from polarism.compute_engine import compute_engine
from polarism.config.simulation_parameters import (
    BoundaryConditionParameters,
)

if TYPE_CHECKING:
    import cupy as cp
    import numpy as np


class AbsorptionStrategy(ABC):
    """Define the contract for spatial boundary attenuation.

    Concrete strategies provide either a complex potential before a solver
    step or an amplitude mask afterward. Periodic grids wrap across edges;
    closed-interval grids use mirrored Neumann edge values for spatial
    finite differences.

    Attributes
    ----------
    after_step_is_noop : bool
        Whether the strategy leaves the field unchanged after each step.
    """
    after_step_is_noop: bool = False

    @abstractmethod
    def __init__(self):
        """Set up the absorption strategy."""
        pass

    @abstractmethod
    def get_potential_distribution(self) -> Union[np.ndarray, cp.ndarray]:
        """Return potential distribution.

        Uses the configured model and grid state.

        Returns
        -------
        array_like or float
            Complex CAP potential in meV or scalar zero."""
        pass

    def set_time_step(self, dt: float) -> None:
        """Receive the solver time step before the first ``apply_absorption`` call.

        Uses the configured model and grid state.

        Parameters
        ----------
        dt : float
            Solver step duration in ps."""

    def density_loss_rate(self) -> Union[np.ndarray, cp.ndarray, None]:
        """Return the spatial density attenuation rate when available.

        Returns
        -------
        numpy.ndarray or cupy.ndarray or None
            Density loss rate in 1/ps with shape ``grid.shape``, or None
            when the strategy does not expose a matching noise rate.
        """
        return None

    @abstractmethod
    def apply_absorption(
        self, psi: Union[np.ndarray, cp.ndarray]
    ) -> Union[np.ndarray, cp.ndarray]:
        """Apply absorption.

        Uses the configured model and grid state.

        Parameters
        ----------
        psi : numpy.ndarray or cupy.ndarray
            Complex field shaped (batch, component, nx) or (batch, component, ny, nx).

        Returns
        -------
        array_like
            Field shaped like psi after optional attenuation."""
        return psi


def create_absorption_profile(
    shape: tuple[int, ...], cfg_absorption: BoundaryConditionParameters
) -> Union[np.ndarray, cp.ndarray]:
    """Create absorption profile.

    Uses the configured model and grid state.

    Parameters
    ----------
    shape : tuple[int, ...]
        Spatial shape (nx,) or (ny, nx).
    cfg_absorption : BoundaryConditionParameters
        Absorption profile type sin2 or parabolic and fractional edge width.

    Returns
    -------
    numpy.ndarray or cupy.ndarray
        Dimensionless symmetric edge ramp of shape shape.

    Raises
    ------
    ValueError
        If a positive-width profile has unsupported type."""
    xp = compute_engine.xp
    nx = shape[-1]
    if len(shape) == 1:
        if cfg_absorption.mask_width_percent <= 0:
            return xp.zeros(shape)
        width_x = min(int(nx / 2), max(1, int(nx * cfg_absorption.mask_width_percent)))
        if width_x == 0:
            return xp.zeros(shape)
        ramp_base = xp.linspace(0, xp.pi / 2, width_x + 1)[1:]
        if cfg_absorption.profile_type == "sin2":
            ramp = xp.sin(ramp_base) ** 2
        elif cfg_absorption.profile_type == "parabolic":
            ramp = (ramp_base * (2 / xp.pi)) ** 2
        else:
            raise ValueError("Unsupported profile type")
        profile = xp.zeros(nx)
        profile[:width_x] = ramp[::-1]
        profile[-width_x:] = ramp
        return profile
    ny = shape[0]

    if cfg_absorption.mask_width_percent <= 0:
        return xp.zeros((ny, nx))

    width_x = max(1, int(nx * cfg_absorption.mask_width_percent))
    width_y = max(1, int(ny * cfg_absorption.mask_width_percent))

    width_x = min(int(nx / 2), width_x)
    width_y = min(int(ny / 2), width_y)

    x_ramp_base = xp.linspace(0, xp.pi / 2, width_x + 1)[1:]
    y_ramp_base = xp.linspace(0, xp.pi / 2, width_y + 1)[1:]

    if cfg_absorption.profile_type == "sin2":
        ramp_x_1d = xp.sin(x_ramp_base) ** 2
        ramp_y_1d = xp.sin(y_ramp_base) ** 2
    elif cfg_absorption.profile_type == "parabolic":
        ramp_x_1d = (x_ramp_base * (2 / xp.pi)) ** 2
        ramp_y_1d = (y_ramp_base * (2 / xp.pi)) ** 2
    else:
        raise ValueError("Unsupported profile type")

    profile_x = xp.zeros(nx)
    profile_y = xp.zeros(ny)

    profile_x[:width_x] = ramp_x_1d[::-1]
    profile_x[-width_x:] = ramp_x_1d

    profile_y[:width_y] = ramp_y_1d[::-1]
    profile_y[-width_y:] = ramp_y_1d

    profile_2d = xp.maximum(profile_y[:, xp.newaxis], profile_x[xp.newaxis, :])

    return profile_2d
