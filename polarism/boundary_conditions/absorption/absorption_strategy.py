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
    step or an amplitude mask afterward.

    Attributes
    ----------
    after_step_is_noop : bool
        Whether the strategy leaves the field unchanged after each step.
    uses_standard_profile : bool
        Whether config validation checks the built-in profile types.
    uses_batched_hbar : bool
        Whether ``set_batch_hbar`` updates a member-specific potential.
    """
    after_step_is_noop: bool = False
    uses_standard_profile: bool = False
    uses_batched_hbar: bool = False

    @abstractmethod
    def __init__(self):
        """Set up the absorption strategy."""
        pass

    @abstractmethod
    def get_potential_distribution(self) -> Union[np.ndarray, cp.ndarray]:
        """Return the pre-step potential in meV, or zero for a mask.

        Returns
        -------
        array_like or float
            Complex CAP potential in meV or scalar zero."""
        pass

    def set_time_step(self, dt: float) -> None:
        """Receive the solver time step before the first ``apply_absorption`` call.

        Parameters
        ----------
        dt : float
            Solver step duration in ps."""

    def set_batch_hbar(self, hbar) -> None:
        """Update a potential that depends on member-specific hbar.

        Parameters
        ----------
        hbar : array_like
            Member values in meV ps, shaped for field broadcasting.
        """
        raise NotImplementedError("Strategy declares no batched hbar support")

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
        """Return the field after any post-step attenuation.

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
    """Build symmetric edge ramps, combining 2D axes by their maximum.

    Parameters
    ----------
    shape : tuple[int, ...]
        Spatial shape (nx,) or (ny, nx).
    cfg_absorption : BoundaryConditionParameters
        Profile type and edge width as a fraction of axis cell count.

    Returns
    -------
    numpy.ndarray or cupy.ndarray
        Dimensionless symmetric edge ramp of ``shape``. A size-one axis
        contributes zero; positive widths use at least one cell and at most
        half the axis, rounding the configured fraction down.

    Raises
    ------
    ValueError
        If a positive-width profile has unsupported type."""
    xp = compute_engine.xp
    if cfg_absorption.mask_width_percent <= 0:
        return xp.zeros(shape)

    def axis_profile(size: int):
        width = min(size // 2, max(1, int(size * cfg_absorption.mask_width_percent)))
        profile = xp.zeros(size)
        if width == 0:
            return profile
        base = xp.linspace(0, xp.pi / 2, width + 1)[1:]
        if cfg_absorption.profile_type == "sin2":
            ramp = xp.sin(base) ** 2
        elif cfg_absorption.profile_type == "parabolic":
            ramp = (base * (2 / xp.pi)) ** 2
        else:
            raise ValueError("Unsupported profile type")
        profile[:width] = ramp[::-1]
        profile[-width:] = ramp
        return profile

    profile_x = axis_profile(shape[-1])
    if len(shape) == 1:
        return profile_x
    profile_y = axis_profile(shape[0])
    return xp.maximum(profile_y[:, xp.newaxis], profile_x[xp.newaxis, :])
