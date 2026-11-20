"""Periodic condensate x centre observable."""
from polarism.compute_engine import compute_engine
from polarism.results import ResultNode, register_observable


@register_observable("example-center-x")
def center_of_mass_x(controller):
    """Measure the circular density mean on a periodic x axis.

    An empty or uniform field has no defined circular mean and returns zero.

    Parameters
    ----------
    controller : SimulationController
        Simulation owning the field and grid; used by the registry API.

    Returns
    -------
    ResultNode
        Scalar observable in um, computed from |psi|^2 on each sample.
    """
    def compute(**context):
        xp = compute_engine.xp
        density = xp.abs(context["state"].psi) ** 2
        grid = context["grid"]
        origin = grid.X.min()
        phase = 2 * xp.pi * (grid.X - origin) / grid.lx
        moment = (density * xp.exp(1j * phase)).sum()
        position = origin + xp.mod(xp.angle(moment) * grid.lx / (2 * xp.pi), grid.lx)
        position = xp.mod(position + grid.lx / 2, grid.lx) - grid.lx / 2
        return xp.where(xp.abs(moment) <= 1e-12 * density.sum(), 0.0, position)

    return ResultNode(
        name="center_x", label="Condensate centre x", units="µm",
        compute_fn=compute, reduce_dim_fn=lambda value: value,
        cmap=None, scaling=None, clim=None, expose=True, save=True,
        cut=None, is_field=False,
    )

POLARISM_PLUGIN_API = 2
