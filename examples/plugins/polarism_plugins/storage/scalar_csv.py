"""Small CSV backend for scalar result nodes."""
from __future__ import annotations

import csv

from polarism.results.storage import BaseStorage, register_storage


@register_storage("example-scalar-csv")
class ScalarCSVStorage(BaseStorage):
    """Write scalar nodes to a single CSV file."""

    def __init__(self, output_dir, batch_size, config, x, y, context):
        """Prepare a CSV destination for scalar result nodes.

        Parameters
        ----------
        output_dir : pathlib.Path
            Directory in which scalars.csv is written.
        batch_size : int
            Number of samples buffered before flushing.
        config : Config
            Simulation settings; unused by this example.
        x : ndarray
            x coordinates in um; unused by this example.
        y : ndarray
            y coordinates in um; unused by this example.
        context : dict
            Extra result context; unused by this example.
        """
        super().__init__(output_dir, batch_size)
        self.path = output_dir / "scalars.csv"
        self.columns = None

    def add_to_batch(self, t, nodes, **context):
        """Buffer saveable scalar nodes at one sample time.

        Parameters
        ----------
        t : float
            Sample time in ps.
        nodes : iterable[ResultNode]
            Result nodes; field nodes and unsaved nodes are skipped.
        **context : object
            Evaluation context passed through to the base storage class.
        """
        scalars = [node for node in nodes if node.save and not node.is_field]
        super().add_to_batch(t, scalars, **context)

    def dump_batch(self):
        """Append buffered scalar rows."""
        if not self.time_buffer:
            return
        columns = list(self.scalar_buffers)
        if self.columns is None:
            self.columns = columns
        with self.path.open("a", newline="") as stream:
            writer = csv.writer(stream)
            if self.total_saved == 0:
                writer.writerow(["time", *self.columns])
            for index, t in enumerate(self.time_buffer):
                writer.writerow([t, *(self.scalar_buffers[name][index] for name in self.columns)])
        self.total_saved += len(self.time_buffer)
        self._clear_buffers()

    def write_static(self, name, field):
        """Ignore a static spatial result.

        Parameters
        ----------
        name : str
            Result field name.
        field : ndarray
            Static field of grid shape; unused by this scalar-only format.
        """

    def finalize(self):
        """Flush the remaining rows."""
        self.dump_batch()

POLARISM_PLUGIN_API = 2
