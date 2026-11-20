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

        Raises
        ------
        ValueError
            If the supplied label is not a nonempty string.
        """
        super().__init__(cfg)
        self.grid_type = cfg.grid_type
        self.label = cfg.extra.get("label", "example")
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("grid.extra.label must be a nonempty string")

POLARISM_PLUGIN_API = 2
