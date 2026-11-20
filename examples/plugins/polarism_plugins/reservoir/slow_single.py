"""A one-field reservoir implemented directly from AbstractReservoir."""

from polarism.compute_engine import compute_engine
from polarism.config.dtype_utils import real_dtype
from polarism.reservoir import AbstractReservoir, register_reservoir
from polarism.reservoir.laplacian import real_laplacian


@register_reservoir("example-slow-single")
class SlowSingleReservoir(AbstractReservoir):
    """Evolve one diffusing reservoir density with reduced decay.

    The rate is pump - (gamma_r + R*|psi|^2)*nR + D*laplacian(nR).

    Attributes
    ----------
    xp : module
        Active NumPy or CuPy backend.
    config : ReservoirParameters
        Reservoir settings and optional decay_factor.
    gamma_r : float
        Adjusted population decay in 1/ps.
    R : float
        Stimulated scattering coefficient in um^2/ps.
    diffusion : float
        Diffusion coefficient in um^2/ps.
    dx : float
        x spacing in um.
    dy : float or None
        y spacing in um, or None in 1D.
    boundary : str
        Grid boundary convention.
    nR : ndarray
        Active density of shape (1, 1, nx) or (1, 1, ny, nx),
        in 1/um^2.
    """
    def __init__(self, reservoir_config, physics, grid, precision="double"):
        """Allocate zero reservoir density on the chosen mesh.

        Parameters
        ----------
        reservoir_config : ReservoirParameters
            Optional extra.decay_factor multiplies gamma_R.
        physics : PhysicsConstants
            gamma_R in 1/ps, R in um^2/ps, and diffusion in um^2/ps.
        grid : SimulationGrid
            Mesh with spacing in um and shape (nx,) or (ny, nx).
        precision : str, default "double"
            "single" or "double" real density precision.
        """
        self.xp = compute_engine.xp
        self.config = reservoir_config
        self.gamma_r = physics.gamma_R * reservoir_config.extra.get("decay_factor", 1.0)
        self.R = physics.R
        self.diffusion = physics.reservoir_diffusion_R
        self.dx = grid.dx
        self.dy = grid.dy if grid.ndim == 2 else None
        self.boundary = grid.boundary
        self.nR = self.xp.zeros((1, 1, *grid.shape), dtype=real_dtype(self.xp, precision))

    def get_state(self):
        """Expose the single canonical reservoir field.

        Returns
        -------
        tuple[ndarray]
            Density with shape (1, 1, nx) or (1, 1, ny, nx), in 1/um^2.
        """
        return (self.nR,)

    def set_state(self, state):
        """Replace the reservoir field after clipping negative density.

        Parameters
        ----------
        state : tuple[ndarray]
            One canonical density array in 1/um^2.
        """
        self.nR = self.xp.maximum(state[0], 0).astype(self.nR.dtype, copy=False)

    def get_reservoir_density(self):
        """Expose density without singleton batch and component axes.

        Returns
        -------
        ndarray
            Active density of grid.shape in 1/um^2.
        """
        return self.nR[0, 0]

    def get_derivatives(self, psi, pump, state, rho=None):
        """Evaluate pump, loss, scattering, and optional diffusion.

        Parameters
        ----------
        psi : ndarray
            Condensate field of canonical shape in sqrt(1/um^2).
        pump : ndarray
            Reservoir injection rate, broadcastable to density, in
            1/(um^2 ps).
        state : tuple[ndarray]
            One reservoir density in 1/um^2.
        rho : ndarray or None, default None
            Condensate density in 1/um^2; computed from psi if absent.

        Returns
        -------
        tuple[ndarray]
            Reservoir derivative of canonical shape in 1/(um^2 ps).
        """
        density = state[0]
        if rho is None:
            rho = psi.real * psi.real + psi.imag * psi.imag
        rate = pump - (self.gamma_r + self.R * rho) * density
        if self.diffusion != 0:
            rate += self.diffusion * real_laplacian(
                density, self.xp, self.dx, self.dy, self.boundary
            )
        return (rate,)

    def step(self, dt, psi_mid, pump):
        """Advance reservoir density with an explicit midpoint step.

        Parameters
        ----------
        dt : float
            Step duration in ps.
        psi_mid : ndarray
            Midpoint condensate field in sqrt(1/um^2).
        pump : ndarray
            Reservoir injection in 1/(um^2 ps).
        """
        fields0 = self.get_state()
        (k1,) = self.get_derivatives(psi_mid, pump, fields0)
        midpoint = (fields0[0] + 0.5 * dt * k1,)
        (k2,) = self.get_derivatives(psi_mid, pump, midpoint)
        self.set_state((fields0[0] + dt * k2,))

    def make_result_nodes(self):
        """Expose no additional result nodes for this example.

        Returns
        -------
        list
            Empty list.
        """
        return []

POLARISM_PLUGIN_API = 2
