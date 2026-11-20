"""Result node definitions."""
from __future__ import annotations

from types import FunctionType
from typing import TYPE_CHECKING, Any

from polarism.compute_engine import compute_engine

if TYPE_CHECKING:
    import numpy as np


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
    scaling : str or None
        Requested display scaling mode.
    clim : tuple[float, float] or None
        Fixed color limits in observable units.
    expose : bool
        Whether the observable appears in live scalar output.
    save : bool
        Whether the observable is written to result storage.
    cut : bool or None
        Whether spatial cuts are requested for this node.
    is_field : bool
        Whether the value is a spatial field rather than a scalar.
    static : mapping or bool
        Time-independent arrays, or the static-dataset flag.
    label : str or None
        Human-readable plot label; empty or None uses the result name.
    units : str or None
        Physical units used for saved values and plot labels."""
    name: str
    compute_fn: FunctionType
    reduce_dim_fn: FunctionType
    cmap: str | None
    scaling: str | None
    clim: tuple[float, float] | None
    expose: bool
    save: bool
    cut: bool | None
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
        scaling: str | None,
        clim: tuple[float, float] | None,
        expose: bool,
        save: bool,
        cut: bool | None,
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
        scaling : str | None
            str or None; rendering scale identifier.
        clim : tuple[float, float] | None
            tuple of float or None; fixed lower and upper color limits in result units.
        expose : bool
            bool; whether live scalar display may show the result.
        save : bool
            bool; whether to save the result.
        cut : bool | None
            bool or None; whether spatial cuts are available.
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
        self.scaling = scaling
        self.clim = clim
        self.expose = expose
        self.save = save
        self.cut = cut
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

    def compute_device(self, **context) -> tuple[Any, Any]:
        """Compute the field and reduced value on the active backend.

        Parameters
        ----------
        context : mapping
            simulation context passed to the observable, including state and grid when needed.

        Returns
        -------
        tuple of arrays
            backend-native field and reduced scalar or member vector."""
        field_raw = self.compute_field_device(**context)
        reduced_raw = self.reduce_dim_fn(field_raw)
        return field_raw, reduced_raw

    def compute_cpu(self, **context) -> tuple[np.ndarray, Any]:
        """Compute the field and reduced value on the CPU.

        Parameters
        ----------
        context : mapping
            simulation context passed to the observable, including state and grid when needed.

        Returns
        -------
        tuple of arrays
            CPU field and reduced value with the same shapes and units as the node."""
        field_raw, reduced_raw = self.compute_device(**context)
        return compute_engine.to_cpu(field_raw), compute_engine.to_cpu(reduced_raw)

    def compute_field_cpu(self, **context) -> np.ndarray:
        """Compute the field value on the CPU.

        Parameters
        ----------
        context : mapping
            simulation context passed to the observable, including state and grid when needed.

        Returns
        -------
        ndarray
            CPU field with the observable spatial shape and units."""
        field_raw = self.compute_fn(**context)
        return compute_engine.to_cpu(field_raw)

    def compute_reduced_cpu(self, **context) -> Any:
        """Compute the reduced value on the CPU.

        Parameters
        ----------
        context : mapping
            simulation context passed to the observable, including state and grid when needed.

        Returns
        -------
        ndarray or scalar
            CPU reduced observable in node units."""
        field_raw = self.compute_fn(**context)
        reduced_raw = self.reduce_dim_fn(field_raw)
        return compute_engine.to_cpu(reduced_raw)
