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
        """Accept the factory arguments without creating boundary state.

        Parameters
        ----------
        grid : SimulationGrid | None
            Unused grid supplied by the factory.
        absorption_cfg : BoundaryConditionParameters | None
            Unused absorption configuration supplied by the factory.
        physics_constants : PhysicsConstants | None
            Unused physics constants supplied by the factory."""
        super().__init__()

    def get_potential_distribution(self) -> Union[np.ndarray, cp.ndarray]:
        """Return zero because no edge potential is applied.

        Returns
        -------
        float
            Zero potential in meV."""
        return 0.0

    def apply_absorption(
        self, psi: Union[np.ndarray, cp.ndarray]
    ) -> Union[np.ndarray, cp.ndarray]:
        """Return psi unchanged.

        Parameters
        ----------
        psi : numpy.ndarray or cupy.ndarray
            Complex field shaped (batch, component, nx) or (batch, component, ny, nx).

        Returns
        -------
        array_like
            The same psi object."""
        return psi
