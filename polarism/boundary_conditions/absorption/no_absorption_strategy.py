"""No-op absorption."""
from __future__ import annotations

from typing import TYPE_CHECKING, Union

from polarism.boundary_conditions.absorption.absorption_registry import (
    register_absorption,
)
from polarism.boundary_conditions.absorption.absorption_strategy import (
    AbsorptionStrategy,
)

if TYPE_CHECKING:
    import cupy as cp
    import numpy as np

    from polarism.config.simulation_parameters import (
        BoundaryConditionParameters,
        PhysicsConstants,
    )
    from polarism.grid.simulation_grid import SimulationGrid


@register_absorption("no-absorption")
class NoAbsorptionStrategy(AbsorptionStrategy):
    """Leave the field unchanged at the boundary."""
    after_step_is_noop = True

    def __init__(
        self,
        grid: SimulationGrid | None,
        absorption_cfg: BoundaryConditionParameters | None,
        physics_constants: PhysicsConstants | None,
    ):
        """Set up the no absorption strategy.

        Uses the configured model and grid state.

        Parameters
        ----------
        grid : SimulationGrid | None
            Simulation grid with spatial axes (nx,) or (ny, nx), coordinates in um.
        absorption_cfg : BoundaryConditionParameters | None
            Absorption type, edge width, and strength in 1/ps.
        physics_constants : PhysicsConstants | None
            Physical constants including hbar in meV ps."""
        super().__init__()

    def get_potential_distribution(self) -> Union[np.ndarray, cp.ndarray]:
        """Return potential distribution.

        Uses the configured model and grid state.

        Returns
        -------
        array_like or float
            Complex CAP potential in meV or scalar zero."""
        return 0.0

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
