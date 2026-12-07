"""Live result plotting."""
from __future__ import annotations

import sys
import warnings
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.image import AxesImage

from polarism.results.result_groups import Results2D, ResultScalar, ResultScalarGroup


class RealTimeVisualization:
    """Plot fields and scalars during a run.

    Attributes
    ----------
    fields_2d : list[Results2D]
        Two-dimensional fields plotted in the upper row.
    scalars : list[ResultScalar]
        Scalar traces to display.
    scalar_groups : list[ResultScalarGroup]
        Groups of labeled scalar traces to display.
    tmax : float
        Expected final simulation time in ps.
    extent : list[float]
        Plot bounds [xmin, xmax, ymin, ymax] in µm.
    pause_s : float
        Matplotlib event-loop pause in seconds.
    axes : ndarray
        Matplotlib axes arranged as two rows of plot panels.
    fig : Figure
        Matplotlib figure containing the live plots.
    _closed : bool
        Whether the plot window was closed by the user.
    _disabled : bool
        Whether a display error disabled further live updates."""
    _initialized: bool
    _closed: bool
    _scalar_times: dict[str, list[float]]
    _group_times: dict[str, dict[str, list[float]]]
    _scalar_data: dict[str, list[float]]
    _group_data: dict[str, dict[str, list[float]]]
    _scalar_axes: dict[str, Axes]
    _group_axes: dict[str, Axes]
    _im: dict[str, AxesImage]
    _clim_fixed: dict[str, bool]
    _lines: dict[str, Any]
    _group_lines: dict[str, dict[str, Any]]

    fields_2d: list[Results2D]
    scalars: list[ResultScalar]
    scalar_groups: list[ResultScalarGroup]
    tmax: float
    extent: list[float]
    pause_s: float
    axes: np.ndarray
    fig: Figure

    def __init__(
        self,
        fields_2d: list[Results2D],
        scalars: list[ResultScalar],
        scalar_groups: list[ResultScalarGroup],
        tmax: float,
        grid_extent: list[float],
        pause_s: float = 0.001,
    ):
        """Set up live plots for the requested results.

        Parameters
        ----------
        fields_2d : list[Results2D]
            list of Results2D; field descriptors for the upper plot row.
        scalars : list[ResultScalar]
            Scalar descriptors to display.
        scalar_groups : list[ResultScalarGroup]
            Group descriptors to display.
        tmax : float
            float; expected final simulation time in ps.
        grid_extent : list[float]
            list of float; image bounds [xmin, xmax, ymin, ymax] in µm.
        pause_s : float
            float; GUI event-loop pause in seconds; default 0.001."""
        self.fields_2d = fields_2d
        self.scalars = scalars
        self.scalar_groups = scalar_groups
        self.tmax = tmax
        self.extent = grid_extent
        self.pause_s = pause_s
        self._initialized = False
        self._closed = False
        self._disabled = False
        self._scalar_times = {s.name: [] for s in scalars}
        self._group_times = {
            g.name: {label: [] for label in g.labels} for g in scalar_groups
        }
        self._scalar_data = {s.name: [] for s in scalars}
        self._group_data = {
            g.name: {label: [] for label in g.labels} for g in scalar_groups
        }
        self._scalar_axes = {}
        self._group_axes = {}

    def _init_figure(self) -> None:
        """Create the matplotlib figure and artists."""
        import matplotlib.pyplot as plt

        n_fields = len(self.fields_2d)
        n_scalars = len(self.scalars) + len(self.scalar_groups)
        ncols = max(1, max(n_fields, n_scalars))
        self.fig, self.axes = plt.subplots(
            2, ncols, figsize=(5 * ncols, 8), squeeze=False
        )
        self.fig.canvas.mpl_connect("close_event", self._on_close)
        self._im = {}
        self._clim_fixed = {}
        self._colorbars = {}
        for i, field in enumerate(self.fields_2d):
            ax = self.axes[0, i]
            im = ax.imshow(
                np.zeros((10, 10)), extent=self.extent, origin="lower", cmap=field.cmap
            )
            ax.set_title(field.label or field.name)
            cbar = self.fig.colorbar(im, ax=ax, shrink=0.8)
            self._colorbars[field.name] = cbar
            if field.clim is not None:
                im.set_clim(field.clim[0], field.clim[1])
                self._clim_fixed[field.name] = True
            else:
                self._clim_fixed[field.name] = False
            self._im[field.name] = im
        for i in range(n_fields, ncols):
            self.axes[0, i].axis("off")
        self._lines = {}
        self._group_lines = {}
        col = 0
        for s in self.scalars:
            ax = self.axes[1, col]
            (line,) = ax.plot([], [], color=s.color)
            ax.set_title(s.label or s.name)
            ax.grid(True)
            self._lines[s.name] = line
            self._scalar_axes[s.name] = ax
            col += 1
        for g in self.scalar_groups:
            ax = self.axes[1, col]
            self._group_lines[g.name] = {}
            for label in g.labels:
                (line,) = ax.plot([], [], label=label)
                self._group_lines[g.name][label] = line
            ax.legend()
            ax.set_title(g.name)
            ax.grid(True)
            self._group_axes[g.name] = ax
            col += 1
        for i in range(col, ncols):
            self.axes[1, i].axis("off")
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.001)
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def update(
        self,
        t: float,
        fields: dict[str, np.ndarray] | None = None,
        scalars: dict[str, float] | None = None,
        scalar_groups: dict[str, dict[str, float]] | None = None,
    ) -> None:
        """Update the plots with new fields and scalars.

        Parameters
        ----------
        t : float
            float; simulation time in ps.
        fields : dict[str, np.ndarray] | None
            mapping; field arrays, keyed by observable name; shapes include spatial axes.
        scalars : dict[str, float] | None
            Scalar values keyed by observable name.
        scalar_groups : dict[str, dict[str, float]] | None
            Group values keyed by group name and label."""
        import matplotlib.pyplot as plt

        if self._closed or self._disabled:
            return
        if not self._initialized:
            self._init_figure()
            self._initialized = True
        if "ipykernel" not in sys.modules and not plt.fignum_exists(self.fig.number):
            self._closed = True
            return
        if fields:
            for name, data in fields.items():
                if name in self._im:
                    self._im[name].set_data(data)
                    if not self._clim_fixed[name]:
                        vmin, vmax = float(np.nanmin(data)), float(np.nanmax(data))
                        if np.isfinite(vmin) and np.isfinite(vmax):
                            if vmax > vmin:
                                self._im[name].set_clim(vmin, vmax)
                            else:
                                self._im[name].set_clim(
                                    vmin - abs(vmin) * 0.1 - 1e-30,
                                    vmax + abs(vmax) * 0.1 + 1e-30,
                                )
                            self._colorbars[name].update_normal(self._im[name])
        if scalars:
            for name, value in scalars.items():
                if name not in self._lines:
                    continue
                self._scalar_times[name].append(t)
                self._scalar_data[name].append(value)
                self._lines[name].set_data(self._scalar_times[name], self._scalar_data[name])
                ax = self._scalar_axes[name]
                ax.set_xlim(0, max(1e-5, t))
                ax.relim()
                ax.autoscale_view(scaley=True, scalex=False)
        if scalar_groups:
            for gname, values in scalar_groups.items():
                if gname not in self._group_lines:
                    continue
                for label, value in values.items():
                    if label in self._group_lines[gname]:
                        self._group_times[gname][label].append(t)
                        self._group_data[gname][label].append(value)
                        self._group_lines[gname][label].set_data(
                            self._group_times[gname][label], self._group_data[gname][label]
                        )
                ax = self._group_axes[gname]
                ax.set_xlim(0, max(1e-5, t))
                ax.relim()
                ax.autoscale_view(scaley=True, scalex=False)
        try:
            if "ipykernel" in sys.modules:
                from IPython.display import clear_output, display

                self.fig.canvas.draw()
                clear_output(wait=True)
                display(self.fig)
            else:
                plt.draw()
                plt.pause(self.pause_s)
        except Exception as exc:
            self._disabled = True
            warnings.warn(f"Live view disabled after display error: {exc}", RuntimeWarning, stacklevel=2)

    def _on_close(self, event) -> None:
        """Mark the window as closed."""
        self._closed = True
