"""Validated per-member physics values for solver and reservoir backends."""
from __future__ import annotations

from dataclasses import fields
from numbers import Integral

import numpy as np

from polarism.config.simulation_parameters import PhysicsConstants
from polarism.config.physics_rules import PHYSICS_NONNEGATIVE, PHYSICS_POSITIVE


_FLOAT_FIELDS = frozenset(
    field.name for field in fields(PhysicsConstants)
    if field.type is float or field.type == "float"
)


class BatchPhysics:
    """Hold per-member physics values for a batch.

    Attributes
    ----------
    host : dict[str, numpy.ndarray]
        Named finite host arrays, each of shape (batch,).
    size : int or None
        Batch length, or None if no coefficient varies.
    members : int
        Number of batch members, also when no coefficient varies.
    physics : PhysicsConstants
        Scalar fallback coefficients.
    xp : module
        NumPy or CuPy array backend.
    ndim : int
        Number of spatial axes.
    arrays : dict[str, ndarray]
        Backend arrays of shape (batch, 1, 1[, 1]) for broadcasting.
    """

    def __init__(self, physics, values, xp, precision="double", ndim=2, members=None):
        """Validate and broadcast per-member coefficients.

        Parameters
        ----------
        physics : PhysicsConstants
            Scalar fallback model constants with each field's physical units.
        values : dict[str, array_like] or BatchPhysics
            Float physics fields mapped to finite nonempty arrays of shape
            (batch,), in the same units as their scalar counterparts.
        xp : module
            NumPy or CuPy backend.
        precision : str, default "double"
            "single" selects float32; other values select float64.
        ndim : int, default 2
            Spatial dimension used for broadcast singleton axes.
        members : int or None, default None
            Number of batch members. Defaults to the coefficient batch length
            or 1 if no coefficient varies.

        Raises
        ------
        ValueError
            If a field is unknown, non-float, nonfinite, empty, or has a
            different batch length.
        """
        explicit_members = members is not None
        if isinstance(values, BatchPhysics):
            self.host = values.host
            self.size = values.size
            ndim = values.ndim
            if members is None:
                members = values.members
                explicit_members = values._members_explicit
        else:
            self.host = {}
            self.size = None
            for name, value in (values or {}).items():
                if name not in _FLOAT_FIELDS:
                    raise ValueError(f"Unknown or non-float batch_physics field: {name!r}")
                array = np.asarray(value.get() if hasattr(value, "get") else value)
                if array.ndim != 1 or array.size == 0:
                    raise ValueError(f"batch_physics.{name} must be a nonempty 1-D array")
                if array.dtype.kind not in "iuf":
                    raise ValueError(f"batch_physics.{name} must contain real numbers")
                array = array.astype(np.float64)
                if self.size is not None and array.size != self.size:
                    raise ValueError(f"batch_physics.{name} has length {array.size}; expected {self.size}")
                if not np.all(np.isfinite(array)):
                    raise ValueError(f"batch_physics.{name} must contain finite values")
                if name in PHYSICS_POSITIVE and np.any(array <= 0):
                    raise ValueError(f"batch_physics.{name} must be > 0")
                if name in PHYSICS_NONNEGATIVE and np.any(array < 0):
                    raise ValueError(f"batch_physics.{name} must be >= 0")
                self.size = array.size
                self.host[name] = array
        if members is not None and (isinstance(members, (bool, np.bool_)) or not isinstance(members, (Integral, np.integer)) or members < 1):
            raise ValueError("batch_physics.members must be a positive integer")
        if members is not None and self.size is not None and members != self.size:
            raise ValueError(f"batch_physics.members={members} does not match coefficient length {self.size}")
        self.members = members if members is not None else (self.size if self.size is not None else 1)
        self._members_explicit = explicit_members
        self.physics = physics
        self.xp = xp
        self.ndim = ndim
        dtype = np.float32 if precision == "single" else np.float64
        for name, value in self.host.items():
            if not np.all(np.isfinite(value.astype(dtype))):
                raise ValueError(f"batch_physics.{name} must remain finite in {precision} precision")
        self.arrays = {name: xp.asarray(value, dtype=dtype).reshape((-1, 1, *(1,) * ndim))
                       for name, value in self.host.items()}

    def get(self, name):
        """Select a batched coefficient or its scalar fallback.

        Parameters
        ----------
        name : str
            Physics field name.

        Returns
        -------
        ndarray or float
            Backend array of shape (batch, 1, 1[, 1]) or scalar, in the
            field's physical units; absent fields default to zero.
        """
        return self.arrays.get(name, getattr(self.physics, name, 0.0))

    def any_nonzero(self, name):
        """Check whether a coefficient contributes for any member.

        Parameters
        ----------
        name : str
            Physics field name to inspect.

        Returns
        -------
        bool
            True if any batch value or scalar fallback is nonzero.
        """
        return bool(np.any(self.host[name])) if name in self.host else getattr(self.physics, name, 0.0) != 0.0

    def check(self, field, components=1):
        """Validate a field against the coefficient batch.

        Parameters
        ----------
        field : ndarray
            Field of shape (batch, component, nx) in 1D or
            (batch, component, ny, nx) in 2D.
        components : int, default 1
            Required number of field components.

        Raises
        ------
        ValueError
            If field rank, component count, or batch length differs.
        """
        if field.ndim != self.ndim + 2 or field.shape[1] != components:
            raise ValueError(f"batch_physics requires canonical field shape; got {field.shape}")
        if self.size is None and not self._members_explicit:
            return
        actual = field.shape[0]
        if actual != self.members:
            raise ValueError(f"batch_physics length {self.members} requires state batch size {self.members}; got {actual}")
