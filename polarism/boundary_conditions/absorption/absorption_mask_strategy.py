"""Mask-based absorption."""
from __future__ import annotations

from polarism.boundary_conditions.absorption.absorption_registry import (
    register_absorption,
)
from polarism.boundary_conditions.absorption.absorption_strategy import (
    AbsorptionStrategy,
    create_absorption_profile,
)
from polarism.compute_engine import compute_engine
from polarism.config.simulation_parameters import (
    BoundaryConditionParameters,
    PhysicsConstants,
)
from polarism.grid.simulation_grid import SimulationGrid



@register_absorption("mask")
class AbsorptionMaskStrategy(AbsorptionStrategy):
    """Attenuate the field with a mask after each solver step.

    The amplitude mask is exp(-0.5*strength*profile*dt), giving density
    attenuation rate strength*profile in 1/ps. This post-step splitting
    limits the solver to first order in time.

    Attributes
    ----------
    absorption_profile : numpy.ndarray or cupy.ndarray
        Dimensionless edge ramp of shape grid.shape.
    strength : float
        Density attenuation rate coefficient in 1/ps.
    mask : numpy.ndarray or cupy.ndarray or None
        Amplitude multiplier, prepared by set_time_step.
    _masks_by_dtype : dict
        Cast masks cached by real field dtype for the current time step.
    """
    uses_standard_profile = True
    grid: SimulationGrid
    absorption_cfg: BoundaryConditionParameters

    def __init__(
        self,
        grid: SimulationGrid,
        absorption_cfg: BoundaryConditionParameters,
        physics_constants: PhysicsConstants | None = None
    ):
        """Prepare the profile for a time-step-dependent amplitude mask.

        Parameters
        ----------
        grid : SimulationGrid
            Simulation grid with spatial axes (nx,) or (ny, nx), coordinates in um.
        absorption_cfg : BoundaryConditionParameters
            Absorption type, edge width, and strength in 1/ps.
        physics_constants : PhysicsConstants | None
            Accepted for the factory interface; unused by a mask."""
        self.absorption_profile = create_absorption_profile(grid.shape, absorption_cfg)
        self.strength = absorption_cfg.strength
        self.mask = None
        self._masks_by_dtype = {}

    def set_time_step(self, dt: float) -> None:
        """Build a float64 source mask for the solver time step.

        Parameters
        ----------
        dt : float
            Solver step duration in ps."""
        xp = compute_engine.xp
        self.mask = xp.exp(-0.5 * self.strength * self.absorption_profile * dt)
        self._masks_by_dtype = {self.mask.dtype: self.mask}

    def get_potential_distribution(self):
        """Return zero because attenuation occurs after the step.

        Returns
        -------
        float
            Zero potential in meV."""
        return 0.0

    def density_loss_rate(self):
        """Return the mask density attenuation rate.

        Returns
        -------
        numpy.ndarray or cupy.ndarray
            Spatial density loss rate in 1/ps with shape ``grid.shape``.
        """
        return self.strength * self.absorption_profile

    def apply_absorption(self, psi):
        """Multiply psi by a mask cast to its real dtype.

        Parameters
        ----------
        psi : object
            Complex field shaped (batch, component, nx) or (batch, component, ny, nx).

        Returns
        -------
        array_like
            Attenuated field with the same shape and dtype as psi.

        Raises
        ------
        RuntimeError
            If set_time_step has not prepared the mask."""
        if self.mask is None:
            raise RuntimeError("AbsorptionMaskStrategy.set_time_step must be called before apply_absorption")
        dtype = psi.real.dtype
        mask = self._masks_by_dtype.get(dtype)
        if mask is None:
            mask = self.mask.astype(dtype)
            self._masks_by_dtype[dtype] = mask
        return psi * mask
