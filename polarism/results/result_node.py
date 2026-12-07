"""Result node definitions."""
from __future__ import annotations

from types import FunctionType
from typing import Any


class ResultNode:
    """Describe one computed result.

    A scalar observable in a batched run must compute a device vector with
    one value per member. Field observables must retain the member axis.

    Attributes
    ----------
    name : str
        Stable key used to select and save this observable.
    compute_fn : callable
        Computes the device observable from simulation context.
    reduce_dim_fn : callable
        Reduces a computed field to a scalar or member vector.
    cmap : str or None
        Colormap used when rendering this observable as a field.
    clim : tuple[float, float] or None
        Fixed color limits in observable units.
    expose : bool
        Whether the observable appears in live scalar output.
    save : bool
        Whether the observable is written to result storage.
    is_field : bool
        Whether the value is a spatial field rather than a scalar.
    static : bool
        Whether the field is saved once without a time axis.
    label : str or None
        Human-readable plot label; empty or None uses the result name.
    units : str or None
        Physical units used for saved values and plot labels."""
    name: str
    compute_fn: FunctionType
    reduce_dim_fn: FunctionType
    cmap: str | None
    clim: tuple[float, float] | None
    expose: bool
    save: bool
    is_field: bool
    static: bool
    label: str | None
    units: str | None

    def __init__(
        self,
        name: str,
        compute_fn: FunctionType,
        reduce_dim_fn: FunctionType,
        cmap: str | None,
        clim: tuple[float, float] | None,
        expose: bool,
        save: bool,
        is_field: bool | None = None,
        static: bool = False,
        label: str | None = None,
        units: str | None = None,
    ):
        """Store the functions and metadata for one result.

        Parameters
        ----------
        name : str
            str; registry key or result name.
        compute_fn : FunctionType
            callable; computes an observable from simulation context on the active backend.
        reduce_dim_fn : FunctionType
            callable; reduces an observable field to a scalar or member vector.
        cmap : str | None
            str or None; Matplotlib colormap name for field rendering.
        clim : tuple[float, float] | None
            tuple of float or None; fixed lower and upper color limits in result units.
        expose : bool
            bool; whether live scalar display may show the result.
        save : bool
            bool; whether to save the result.
        is_field : bool | None
            bool or None; field flag; None infers it from cmap.
        static : bool
            bool; whether the dataset lacks a time axis; default False.
        label : str | None
            str or None; human-readable display label.
        units : str | None
            str or None; physical units of the observable."""
        self.name = name
        self.compute_fn = compute_fn
        self.reduce_dim_fn = reduce_dim_fn
        self.cmap = cmap
        self.clim = clim
        self.expose = expose
        self.save = save
        self.is_field = is_field if is_field is not None else (cmap is not None)
        self.static = static
        self.label = label
        self.units = units

    def compute_field_device(self, **context) -> Any:
        """Compute the field on the active backend without evaluating the scalar reduction.

        Parameters
        ----------
        context : mapping
            simulation context passed to the observable, including state and grid when needed.

        Returns
        -------
        array
            backend-native observable field, retaining member axis when batched."""
        return self.compute_fn(**context)

