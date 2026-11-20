from polarism.potential import register_potential


@register_potential("example-parabolic-trap")
def parabolic_trap(X, Y, potential_config):
    """Evaluate a radial quadratic potential centered at the origin.

    Parameters
    ----------
    X : ndarray
        x coordinates in um, shape (ny, nx).
    Y : ndarray
        y coordinates in um, shape (ny, nx).
    potential_config : PotentialParameters
        V1 multiplies x^2 + y^2; its effective units are meV/um^2
        for this example.

    Returns
    -------
    ndarray
        Potential energy in meV, shape (ny, nx).
    """
    return potential_config.V1 * (X**2 + Y**2)

POLARISM_PLUGIN_API = 2
