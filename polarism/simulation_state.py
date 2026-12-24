"""Simulation state storage."""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Union

from polarism.compute_engine import compute_engine
from polarism.config.dtype_utils import complex_dtype, real_dtype
from polarism.noise.initial_field import make_initial_psi
from polarism.initial_condition import create_initial_condition

if TYPE_CHECKING:
    import cupy as cp
    import numpy as np

    from polarism.config.simulation_parameters import InitialConditionParameters

    from polarism.grid.simulation_grid import SimulationGrid


class SimulationState:
    """Store canonical fields and expose public wavefunction views.

    Attributes
    ----------
    t : float
        Current simulation time in ps.
    t0 : float
        Time origin in ps, initially zero.
    step : int
        Number of completed time steps, initially zero.
    batch_size : int
        Number of members, initially one unless requested.
    components : int
        Number of circular polarization channels, 1 or 2.
    batched : bool
        Whether callers explicitly requested a batch axis.
    field : ndarray
        Real-space field, shape (batch, component, nx) or
        (batch, component, ny, nx), in sqrt(1/um^2).
    field_k : ndarray or None
        Spectral cache with the same canonical shape, or None.
    """
    _field: Union[np.ndarray, cp.ndarray] | None
    _field_k: Union[np.ndarray, cp.ndarray] | None
    t: float
    t0: float
    step: int

    def __init__(
        self,
        grid: SimulationGrid,
        eps: float = 1e-3,
        precision: str = "double",
        *,
        mode: str = "complex_gaussian_zero_mean",
        k_cutoff_um: Optional[float] = None,
        seed: Optional[int] = None,
        batch_size: int | None = None,
        initial_condition: InitialConditionParameters | None = None,
        components: int = 1,
    ):
        """Create seeded noise and optionally add a deterministic field.

        Parameters
        ----------
        grid : SimulationGrid
            Spatial mesh, shape (nx,) or (ny, nx), spacing in um.
        eps : float, default 1e-3
            Initial noise amplitude in field units, sqrt(1/um^2).
        precision : str, default "double"
            "single" or "double" floating precision.
        mode : str, default "complex_gaussian_zero_mean"
            Initial noise mode accepted by make_initial_psi.
        k_cutoff_um : float or None, default None
            Wave-number cutoff in 1/um for filtered noise.
        seed : int or None, default None
            Random generator seed. Spin components use independent streams
            derived from this seed; every batch member starts from the same
            realization (sweeps give each member its own ``noise.seed``).
        batch_size : int or None, default None
            Explicit positive batch length; None exposes an unbatched view.
        initial_condition : InitialConditionParameters or None, default None
            Deterministic field added to each noise realization.
        components : int, default 1
            One scalar or two spinor components.

        Raises
        ------
        ValueError
            If batch size or component count is invalid or a scalar state
            receives a two-component deterministic field.
        """
        if batch_size is not None and (
            isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer")
        self.batch_size = 1 if batch_size is None else batch_size
        if components not in (1, 2):
            raise ValueError("components must be 1 or 2")
        self.components = components
        self.batched = batch_size is not None
        self._spatial_shape = grid.shape
        self._fft_axes = tuple(range(-grid.ndim, 0))
        xp = compute_engine.xp
        rdtype = real_dtype(xp, precision)
        cdtype = complex_dtype(xp, precision)
        self._complex_dtype = cdtype
        if initial_condition is not None:
            deterministic = create_initial_condition(grid, initial_condition, xp, cdtype)
            if deterministic is not None and components == 1 and deterministic.shape != grid.shape:
                raise ValueError("scalar state requires a scalar initial condition")
        else:
            deterministic = None
        fields = []
        for component in range(components):
            field = make_initial_psi(
                xp, grid.shape, grid.spacing, eps,
                mode=mode, k_cutoff_um=k_cutoff_um,
                seed=seed, stream=component,
                cdtype=cdtype, rdtype=rdtype,
            )
            if deterministic is not None:
                if components == 1:
                    field = field + deterministic
                elif deterministic.shape == grid.shape:
                    if component == 0:
                        field = field + deterministic
                else:
                    field = field + deterministic[component]
            fields.append(field)
        member = xp.stack(fields)
        self._field = xp.broadcast_to(member, (self.batch_size, *member.shape)).copy()
        self._field_k = None
        self.t = 0.0
        self.t0 = 0.0
        self.step = 0

    @property
    def field(self) -> Union[np.ndarray, cp.ndarray]:
        """Access the canonical real-space field, using inverse FFT if needed.

        Returns
        -------
        ndarray
            Complex field of shape (batch, component, nx) or
            (batch, component, ny, nx), in sqrt(1/um^2).

        Raises
        ------
        ValueError
            If neither a real-space field nor a spectral cache is available.
        """
        if self._field is None:
            self.materialize_psi(compute_engine.xp)
        if self._field is None:
            raise ValueError("SimulationState.field is unavailable")
        return self._field

    @field.setter
    def field(self, value: Union[np.ndarray, cp.ndarray] | None) -> None:
        """Replace real-space data, invalidating the cache for a new array.

        Setting None retains the spectral cache for later reconstruction.

        Parameters
        ----------
        value : ndarray or None
            Complex field of canonical shape in sqrt(1/um^2), or None.

        Raises
        ------
        ValueError
            If an array has the wrong canonical shape.
        """
        if value is not None and value.shape != self._canonical_shape:
            raise ValueError(f"field shape must be {self._canonical_shape}, got {value.shape}")
        self._field = None if value is None else value.astype(self._complex_dtype, copy=False)
        if value is not None:
            self._field_k = None

    @property
    def field_k(self) -> Union[np.ndarray, cp.ndarray] | None:
        """Access the canonical Fourier-space cache.

        Returns
        -------
        ndarray or None
            Complex cache of canonical shape, with x and optional y
            transformed axes, or None when absent.
        """
        return self._field_k

    @field_k.setter
    def field_k(self, value: Union[np.ndarray, cp.ndarray] | None) -> None:
        """Set the canonical Fourier-space cache without changing real-space data.

        Parameters
        ----------
        value : ndarray or None
            Complex spectral field of canonical shape, or None.

        Raises
        ------
        ValueError
            If an array has the wrong canonical shape.
        """
        if value is not None and value.shape != self._canonical_shape:
            raise ValueError(f"field_k shape must be {self._canonical_shape}, got {value.shape}")
        self._field_k = None if value is None else value.astype(self._complex_dtype, copy=False)

    @property
    def _canonical_shape(self) -> tuple[int, ...]:
        return (self.batch_size, self.components, *self._spatial_shape)

    @property
    def _public_shape(self) -> tuple[int, ...]:
        if self.components == 2:
            return ((self.batch_size, 2, *self._spatial_shape) if self.batched
                    else (2, *self._spatial_shape))
        return ((self.batch_size, *self._spatial_shape) if self.batched
                else self._spatial_shape)

    @property
    def psi(self) -> Union[np.ndarray, cp.ndarray]:
        """Access the real-space wavefunction without singleton axes.

        Returns
        -------
        ndarray
            Complex field in sqrt(1/um^2), shape (nx,), (ny, nx),
            (component, ny, nx), or corresponding batch-prefixed form.
        """
        field = self.field
        if self.components == 2:
            return field if self.batched else field[0]
        return field[:, 0] if self.batched else field[0, 0]

    @property
    def psi_plus(self):
        """Access the positive circular polarization.

        Returns
        -------
        ndarray
            Complex field of shape (nx,), (ny, nx), or batch-prefixed
            equivalent, in sqrt(1/um^2).

        Raises
        ------
        AttributeError
            If the state has only one component.
        """
        if self.components != 2:
            raise AttributeError("psi_plus requires a spinor state")
        return self.psi[:, 0] if self.batched else self.psi[0]

    @property
    def psi_minus(self):
        """Access the negative circular polarization.

        Returns
        -------
        ndarray
            Complex field of shape (nx,), (ny, nx), or batch-prefixed
            equivalent, in sqrt(1/um^2).

        Raises
        ------
        AttributeError
            If the state has only one component.
        """
        if self.components != 2:
            raise AttributeError("psi_minus requires a spinor state")
        return self.psi[:, 1] if self.batched else self.psi[1]

    @psi.setter
    def psi(self, value: Union[np.ndarray, cp.ndarray] | None) -> None:
        """Replace the public-shape real-space field.

        Parameters
        ----------
        value : ndarray or None
            Complex field in sqrt(1/um^2) with the public shape, or None
            to clear the real-space field while retaining its spectral cache.

        Raises
        ------
        ValueError
            If an array has the wrong public shape.
        """
        if value is None:
            self.field = None
            return
        if value.shape != self._public_shape:
            raise ValueError(f"psi shape must be {self._public_shape}, got {value.shape}")
        self.field = value.reshape(self._canonical_shape)

    @property
    def psi_k(self) -> Union[np.ndarray, cp.ndarray] | None:
        """Access the cached Fourier field without singleton axes.

        Returns
        -------
        ndarray or None
            Complex spectral field with the public spatial, spin, and batch
            axes, or None when no cache exists.
        """
        field_k = self.field_k
        if field_k is None:
            return None
        if self.components == 2:
            return field_k if self.batched else field_k[0]
        return field_k[:, 0] if self.batched else field_k[0, 0]

    @psi_k.setter
    def psi_k(self, value: Union[np.ndarray, cp.ndarray] | None) -> None:
        """Replace the public-shape Fourier cache without changing real-space data.

        Parameters
        ----------
        value : ndarray or None
            Complex spectral field with the public shape, or None.

        Raises
        ------
        ValueError
            If an array has the wrong public shape.
        """
        if value is None:
            self.field_k = None
            return
        if value.shape != self._public_shape:
            raise ValueError(f"psi_k shape must be {self._public_shape}, got {value.shape}")
        self.field_k = value.reshape(self._canonical_shape)

    def materialize_psi(self, xp) -> None:
        """Inverse-transform the spectral cache when real-space data is absent.

        Parameters
        ----------
        xp : module
            NumPy or CuPy backend providing fft.ifft and fft.ifft2.

        Raises
        ------
        ValueError
            If both real-space field and spectral cache are absent.
        """
        if self._field is None:
            if self._field_k is None:
                raise ValueError("Cannot materialize psi without psi_k")
            field = (xp.fft.ifft2(self._field_k, axes=self._fft_axes)
                     if len(self._spatial_shape) == 2
                     else xp.fft.ifft(self._field_k, axis=-1))
            self._field = field.astype(self._complex_dtype, copy=False)

    def invalidate_psi_k(self) -> None:
        """Clear the spectral cache after external real-space mutation."""
        self.field_k = None

    def project_field(self, k_mask) -> None:
        """Apply a spatial Fourier mask shared by all batch members."""
        spectrum = self.field_k
        if spectrum is None:
            xp = compute_engine.xp
            spectrum = (xp.fft.fft2(self.field, axes=self._fft_axes)
                        if len(self._fft_axes) == 2 else xp.fft.fft(self.field, axis=-1))
        self.field_k = spectrum * k_mask
        self.field = None

