"""Complex-cap absorption."""
from __future__ import annotations

from polarism.boundary_conditions.absorption.absorption_registry import (
        register_absorption,
    )

from polarism.boundary_conditions.absorption.absorption_strategy import (
        AbsorptionStrategy,
        create_absorption_profile,
    )

from polarism.config.simulation_parameters import (
    BoundaryConditionParameters,
    PhysicsConstants,
)
from polarism.grid.simulation_grid import SimulationGrid


@register_absorption("cap")
class AbsorptionCapStrategy(AbsorptionStrategy):
    """Contribute a complex absorbing potential before each solver step.

    CAP = -0.5j*hbar*strength*profile. The density attenuation rate is
    strength*profile in 1/ps.

    Attributes
    ----------
    absorption_profile : numpy.ndarray or cupy.ndarray
        Dimensionless spatial edge ramp of shape grid.shape.
    potential_dist : numpy.ndarray or cupy.ndarray
        Complex potential in meV with the same spatial shape.
    """
    after_step_is_noop = True

    grid: SimulationGrid
    absorption_cfg: BoundaryConditionParameters
    physics_constants: PhysicsConstants

    def __init__(
        self,
        grid: SimulationGrid,
        absorption_cfg: BoundaryConditionParameters,
        physics_constants: PhysicsConstants,
    ):
        """Set up the absorption cap strategy.

        CAP = -0.5j*hbar*strength*profile; density decays at strength*profile in 1/ps.

        Parameters
        ----------
        grid : SimulationGrid
            Simulation grid with spatial axes (nx,) or (ny, nx), coordinates in um.
        absorption_cfg : BoundaryConditionParameters
            Absorption type, edge width, and strength in 1/ps.
        physics_constants : PhysicsConstants
            Physical constants including hbar in meV ps."""
        self.absorption_profile = create_absorption_profile(grid.shape, absorption_cfg)
        self.strength = absorption_cfg.strength
        self.potential_dist = (
            -0.5j
            * physics_constants.hbar
            * absorption_cfg.strength
            * self.absorption_profile
        )

    def get_potential_distribution(self):
        """Return potential distribution.

        Uses the configured model and grid state.

        Returns
        -------
        array_like or float
            Complex CAP potential in meV or scalar zero."""
        return self.potential_dist

    def density_loss_rate(self):
        """Return the CAP density attenuation rate.

        Returns
        -------
        numpy.ndarray or cupy.ndarray
            Spatial density loss rate in 1/ps with shape ``grid.shape``.
        """
        return self.strength * self.absorption_profile

    def apply_absorption(self, psi):
        """Apply absorption.

        Uses the configured model and grid state.

        Parameters
        ----------
        psi : object
            Complex field shaped (batch, component, nx) or (batch, component, ny, nx).

        Returns
        -------
        array_like
            Field shaped like psi after optional attenuation."""
        return psi
