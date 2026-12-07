"""Reservoir-free condensate model."""
from __future__ import annotations

from polarism.reservoir.abstract_reservoir import AbstractReservoir
from polarism.reservoir.reservoir_registry import register_reservoir


@register_reservoir("none")
class NoReservoir(AbstractReservoir):
    """Expose the reservoir interface with no density fields."""

    state_names = ()

    def __init__(self, reservoir_config, physics, grid, precision="double", batch_physics=None):
        """Initialize an empty reservoir.

        Uses the configured model and grid state.

        Parameters
        ----------
        reservoir_config : object
            Reservoir type, component count, and result settings.
        physics : object
            Physical rates in 1/ps and diffusion coefficients in um^2/ps.
        grid : object
            Simulation grid with spatial axes (nx,) or (ny, nx), coordinates in um.
        precision : object
            Floating precision, single or double.
        batch_physics : object
            Optional member-specific physical parameters."""
        self.config = reservoir_config
        self._batched = False

    def reset(self, batch_size=None):
        """Record whether the condensate is batched.

        Uses the configured model and grid state.

        Parameters
        ----------
        batch_size : object
            Positive batch count, or None for one unbatched state."""
        self._batched = batch_size is not None

    def step(self, dt, psi, Pxy):
        """Advance no reservoir fields.

        Uses the configured model and grid state.

        Parameters
        ----------
        dt : object
            Solver step duration in ps.
        psi : object
            Complex midpoint field with canonical batch and component axes.
        Pxy : object
            Evaluated pump rate array or broadcastable scalar."""

    def get_reservoir_density(self):
        """Return zero density.

        Uses the configured model and grid state.

        Returns
        -------
        array_like or int
            Active density in public scalar/spinor shape, or zero."""
        return 0

    def make_result_nodes(self):
        """Expose no reservoir result nodes.

        Uses the configured model and grid state.

        Returns
        -------
        list[ResultNode]
            Result descriptors, empty when disabled."""
        return []

    def get_state(self):
        """Return the empty reservoir state.

        Uses the configured model and grid state.

        Returns
        -------
        tuple[array_like, ...]
            State fields in model order, each (batch, component, *grid.shape)."""
        return ()

    def set_state(self, state):
        """Accept only the empty reservoir state.

        Uses the configured model and grid state.

        Parameters
        ----------
        state : object
            State tuple in model order; each field is (batch, component, *grid.shape).

        Raises
        ------
        ValueError
            If state is not empty."""
        if not isinstance(state, (tuple, list)) or len(state) != 0:
            raise ValueError("NoReservoir expects exactly 0 state fields")

    def get_derivatives(self, psi, pump, state, rho=None):
        """Return no reservoir derivatives.

        Uses the configured model and grid state.

        Parameters
        ----------
        psi : object
            Complex field shaped (batch, component, nx) or (batch, component, ny, nx).
        pump : object
            Evaluated pump rate array or broadcastable scalar.
        state : object
            State tuple in model order; each field is (batch, component, *grid.shape).
        rho : object
            Optional condensate density |psi|^2 shaped like psi.

        Returns
        -------
        tuple[array_like, ...]
            State time derivatives in model order, in density/ps."""
        return ()

    def get_active_density(self, state):
        """Return zero active density.

        Uses the configured model and grid state.

        Parameters
        ----------
        state : object
            State tuple in model order; each field is (batch, component, *grid.shape).

        Returns
        -------
        array_like or int
            Active state field in canonical shape, or zero."""
        return 0

    def get_inactive_density(self, state):
        """Return zero inactive density.

        Uses the configured model and grid state.

        Parameters
        ----------
        state : object
            State tuple in model order; each field is (batch, component, *grid.shape).

        Returns
        -------
        array_like or int
            Inactive state field in canonical shape, or zero."""
        return 0
