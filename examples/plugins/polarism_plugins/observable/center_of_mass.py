"""Condensate x centre of mass observable."""
from polarism.compute_engine import compute_engine
from polarism.results import ResultNode, register_observable


@register_observable("example-center-x")
def center_of_mass_x(controller):
    """Measure density-weighted x position on the active backend.

    The denominator is bounded below by 1e-30 to handle an empty field.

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
        return (density * context["grid"].X).sum() / xp.maximum(density.sum(), 1e-30)

    return ResultNode(
        name="center_x", label="Condensate centre x", units="µm",
        compute_fn=compute, reduce_dim_fn=lambda value: value,
        cmap=None, scaling=None, clim=None, expose=True, save=True,
        cut=None, is_field=False,
    )

POLARISM_PLUGIN_API = 2
