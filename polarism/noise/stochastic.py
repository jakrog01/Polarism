"""Apply a counter-based truncated-Wigner increment after each solver step."""
from __future__ import annotations

import numpy as np

from polarism.compute_engine import compute_engine
from polarism.noise.philox import counter_words, cuda_source, normal_pair, philox4x32


def draw_seed() -> int:
    """Resolve a nonnegative seed from operating-system entropy.

    Returns
    -------
    int
        Random seed in the signed 64-bit range.
    """
    return int(np.random.SeedSequence().entropy % (1 << 63))


class NoiseApplier:
    """Apply counter-based truncated-Wigner increments after accepted steps.

    Real and imaginary noise each have variance
    ``strength * (gamma_C + Gamma + R*n_active) * dt / (4*dV)``. The complex
    variance is twice this value. Philox counters depend on cell, step and
    component, so draws do not depend on execution order.

    Attributes
    ----------
    xp : module
        Active NumPy or CuPy backend.
    members : list
        Per-batch simulation configurations.
    precision : str
        ``'single'`` or ``'double'`` arithmetic.
    spatial_n : int
        Number of spatial cells per member.
    volume : float
        Cell volume in um for 1D or um² for 2D.
    dt : float
        Fixed increment interval in ps.
    seeds, gamma, scattering, strength : numpy.ndarray
        Per-member seeds, loss rates in 1/ps, scattering rates in compatible
        density units, and dimensionless noise multipliers.
    absorption_rate : numpy.ndarray or cupy.ndarray or None
        Shared spatial density loss rate in 1/ps, or None when absent.
    active : bool
        Whether Wigner increments are enabled with positive strength.
    k_mask : array or None
        Optional spatial Fourier mask applied after the increment.
    """

    def __init__(self, config, grid, members=None, absorption_rate=None):
        """Cache noise parameters and optionally compile a CUDA increment kernel.

        Parameters
        ----------
        config : SimulationConfig
            Shared solver precision, time step in ps, and noise settings.
        grid : Grid
            Spatial grid providing cell shape and spacing in um.
        members : sequence of SimulationConfig or None
            Per-batch configurations; defaults to ``[config]``.
        absorption_rate : array_like or None
            Shared spatial density loss rate in 1/ps with shape ``grid.shape``.

        Raises
        ------
        ValueError
            If the absorber rate does not match ``grid.shape``.
        """
        self.xp = compute_engine.xp
        self.k_mask = None
        self.members = members or [config]
        self.precision = config.solver.precision
        self.spatial_n = int(np.prod(grid.shape))
        self.volume = float(np.prod(grid.spacing))
        self.dt = float(config.solver.dt)
        self.seeds = np.asarray([member.noise.seed for member in self.members], dtype=np.uint64)
        self.gamma = np.asarray([member.physics.gamma_C for member in self.members], dtype=np.float64)
        self.scattering = np.asarray([member.physics.R for member in self.members], dtype=np.float64)
        self.strength = np.asarray([member.noise.stochastic_strength for member in self.members], dtype=np.float64)
        dtype = self.xp.float32 if self.precision == "single" else self.xp.float64
        self.absorption_rate = None
        if absorption_rate is not None:
            rate = self.xp.asarray(absorption_rate, dtype=dtype)
            if rate.shape != grid.shape:
                raise ValueError("absorption_rate must have shape grid.shape")
            if bool(self.xp.any(rate != 0)):
                self.absorption_rate = self.xp.ascontiguousarray(rate)
        self.active = bool(config.noise.enabled and config.noise.stochastic == "wigner"
                           and np.any(self.strength > 0.0))
        if self.active and compute_engine.use_gpu:
            dtype = self.xp.float32 if self.precision == "single" else self.xp.float64
            self._device_seeds = self.xp.asarray(self.seeds)
            self._device_gamma = self.xp.asarray(self.gamma, dtype=dtype)
            self._device_scattering = self.xp.asarray(self.scattering, dtype=dtype)
            self._device_strength = self.xp.asarray(self.strength, dtype=dtype)
            suffix = self.precision
            self._kernel = self.xp.RawKernel(
                cuda_source(suffix, self.absorption_rate is not None), f"add_wigner_{suffix}")
            if self.absorption_rate is not None:
                self._device_absorption_rate = self.absorption_rate
            self._active_buffer = None

    def apply_arrays(self, field, active_density, step: int):
        """Add one in-place complex Gaussian increment to a real-space field.

        The gain/loss coefficient uses ``gamma_C + Gamma + R*n_active`` with a
        positive variance; spinor components use separate Philox streams.

        Parameters
        ----------
        field : ndarray
            Mutable complex field, axes ``(batch, component, *space)``.
        active_density : ndarray or scalar
            Active reservoir density broadcastable to ``field``; any scalar
            selects no reservoir contribution. Units match the model density.
        step : int
            Global accepted step index used in the Philox counter.
        """
        if not self.active:
            return
        if compute_engine.use_gpu:
            total_n = int(field.size)
            dtype = self.xp.float32 if self.precision == "single" else self.xp.float64
            if self.xp.ndim(active_density) == 0:
                if self._active_buffer is None or self._active_buffer.shape != field.shape:
                    self._active_buffer = self.xp.zeros(field.shape, dtype=dtype)
                else:
                    self._active_buffer.fill(0)
                active_density = self._active_buffer
            else:
                density = self.xp.asarray(active_density)
                if density.shape == field.shape and density.dtype == dtype and density.flags.c_contiguous:
                    active_density = density
                else:
                    if self._active_buffer is None or self._active_buffer.shape != field.shape:
                        self._active_buffer = self.xp.empty(field.shape, dtype=dtype)
                    self.xp.copyto(self._active_buffer, self.xp.broadcast_to(density, field.shape))
                    active_density = self._active_buffer
            kernel = self._kernel
            if field.shape[1] == 2:
                if not hasattr(self, "_spinor_kernel"):
                    source = cuda_source(self.precision, self.absorption_rate is not None,
                                         spinor=True)
                    self._spinor_kernel = self.xp.RawKernel(source,
                                                             f"add_wigner_{self.precision}")
                kernel = self._spinor_kernel
            args = (
                field.view(dtype).ravel(), active_density.ravel(),
                self._device_seeds, self._device_gamma, self._device_scattering,
                self._device_strength, np.uint64(step), self.spatial_n, total_n,
                dtype(self.dt / (4.0 * self.volume)),
            )
            if self.absorption_rate is not None:
                args += (self._device_absorption_rate,)
            kernel(((total_n + 255) // 256,), (256,), args)
            return
        real_dtype = np.float32 if self.precision == "single" else np.float64
        absorption = (self.absorption_rate.reshape(-1)
                      if self.absorption_rate is not None else None)
        density_field = (None if np.ndim(active_density) == 0 else
                         np.broadcast_to(active_density, field.shape))
        for member in range(field.shape[0]):
            if self.strength[member] == 0.0:
                continue
            loss = real_dtype(self.gamma[member])
            if absorption is not None:
                loss = loss + absorption
            if field.shape[1] == 2:
                for component in range(2):
                    words = philox4x32(counter_words(np.arange(self.spatial_n), step, 1 + component),
                                       int(self.seeds[member]))
                    re, im = normal_pair(words, self.precision)
                    density = (0 if density_field is None else
                               density_field[member, component].reshape(-1))
                    sigma = np.sqrt(np.maximum(real_dtype(0), real_dtype(self.strength[member]) *
                                    (loss + real_dtype(self.scattering[member]) * density)
                                    * real_dtype(self.dt / (4.0 * self.volume))))
                    field[member, component] += (sigma * (re + 1j * im)).reshape(field.shape[2:])
                continue
            words = philox4x32(counter_words(np.arange(self.spatial_n), step),
                               int(self.seeds[member]))
            re, im = normal_pair(words, self.precision)
            density = (0 if density_field is None else
                       density_field[member, 0].reshape(-1))
            sigma = np.sqrt(np.maximum(real_dtype(0), real_dtype(self.strength[member]) *
                            (loss + real_dtype(self.scattering[member]) * density)
                            * real_dtype(self.dt / (4.0 * self.volume))))
            field[member, 0] += (sigma * (re + 1j * im)).reshape(field.shape[2:])

    def apply_to_state(self, state, reservoir, step: int):
        """Apply noise in place and invalidate the state's Fourier cache.

        Parameters
        ----------
        state : SimulationState
            State with mutable field axes ``(batch, component, *space)``.
        reservoir : Reservoir
            Reservoir supplying active density at the current step.
        step : int
            Accepted global step index used as the noise counter.
        """
        if not self.active:
            return
        field = state.field
        active = reservoir.get_active_density(reservoir.get_state())
        self.apply_arrays(field, active, step)
        state.invalidate_psi_k()
        if self.k_mask is not None:
            state.project_field(self.k_mask)
