from polarism.boundary_conditions.absorption import register_absorption
from polarism.boundary_conditions.absorption.absorption_strategy import (
    AbsorptionStrategy,
    create_absorption_profile,
)
from polarism.compute_engine import compute_engine


@register_absorption("example-soft-edge")
class SoftEdgeAbsorption(AbsorptionStrategy):
    """Apply an exponential edge mask after each solver step.

    Attributes
    ----------
    after_step_is_noop : bool
        False because the mask changes the field.
    uses_standard_profile : bool
        True because this example uses create_absorption_profile.
    xp : module
        Active NumPy or CuPy backend.
    profile : ndarray
        Dimensionless edge profile of grid.shape.
    strength : float
        Absorption rate scale in 1/ps.
    dt : float or None
        Current solver time step in ps.
    """
    after_step_is_noop = False
    uses_standard_profile = True

    def __init__(self, grid, absorption_cfg, physics_constants):
        """Prepare the edge profile and absorption strength.

        Parameters
        ----------
        grid : SimulationGrid
            Spatial mesh with shape (nx,) or (ny, nx).
        absorption_cfg : BoundaryConditionParameters
            Edge profile settings and strength.
        physics_constants : PhysicsConstants
            Model constants; unused by this example.
        """
        self.xp = compute_engine.xp
        self.profile = create_absorption_profile(grid.shape, absorption_cfg)
        self.strength = absorption_cfg.strength
        self.dt = None

    def set_time_step(self, dt):
        """Store the time step used by the exponential mask.

        Parameters
        ----------
        dt : float
            Solver step in ps.
        """
        self.dt = dt

    def get_potential_distribution(self):
        """Expose zero continuous absorbing potential.

        Returns
        -------
        float
            Zero energy in meV; absorption occurs after the step.
        """
        return 0.0

    def density_loss_rate(self):
        """Report the density loss rate that needs matched vacuum noise.

        Returns
        -------
        ndarray
            Density loss rate strength*profile in 1/ps, shape grid.shape.
        """
        return self.strength * self.profile

    def apply_absorption(self, psi):
        """Damp a field by exp(-strength*dt*profile/2).

        Parameters
        ----------
        psi : ndarray
            Complex condensate field with trailing grid axes, in
            sqrt(1/um^2).

        Returns
        -------
        ndarray
            Damped field of the same shape and units.
        """
        mask = self.xp.exp(-0.5 * self.strength * self.dt * self.profile)
        return psi * mask.astype(psi.real.dtype)

POLARISM_PLUGIN_API = 2
