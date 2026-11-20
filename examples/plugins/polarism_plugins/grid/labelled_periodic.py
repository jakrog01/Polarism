from polarism.grid import register_grid
from polarism.grid.periodic_grid import PeriodicGrid


@register_grid("example-labelled-periodic")
class LabelledPeriodicGrid(PeriodicGrid):
    """Add an arbitrary label to a periodic mesh.

    Attributes
    ----------
    boundary : str
        "periodic" boundary convention.
    label : str
        User-supplied label, default "example".
    """
    boundary = "periodic"

    def __init__(self, cfg):
        """Build the periodic mesh and attach its label.

        Parameters
        ----------
        cfg : GridParameters
            Mesh dimensions and lengths in um; extra.label supplies
            the optional text label.
        """
        super().__init__(cfg)
        self.label = cfg.extra.get("label", "example")

POLARISM_PLUGIN_API = 2
