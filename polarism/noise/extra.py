"""Truncated-Wigner noise for local rates and kinetic relaxation.

Rate channels use Philox stream ``8 + component``. Kinetic streams use
``16 + 8*component + edge_index``: x, y, and the two diagonals for finite
differences, or index zero for a spectral Laplacian. Streams 1 and 2 belong
to the existing local Wigner increment.
"""
from __future__ import annotations

import numpy as np

from polarism.compute_engine import compute_engine
from polarism.noise.philox import counter_words, normal_pair, philox4x32, unit_complex_cuda_source


class ExtraVacuumNoise:
    """Apply local-rate and periodic Laplacian vacuum increments.

    The Laplacian map follows the actual eta operator: ``rk4-fdm``,
    ``rk4-fdm-fused`` and ``rk4-cuda`` use five-point differences unless
    ``rk4-cuda`` selects isotropic nine-point differences. ``ip-rk4`` and
    ``ifrk-fft-cuda`` use the spectral ``grid.k_squared`` operator.

    Attributes
    ----------
    stencil : str
        ``'five-point'``, ``'isotropic-9pt'``, or ``'spectral'``.
    rate_terms : bool
        Whether local rate terms require noise.
    k_mask : array or None
        Optional spatial Fourier mask applied after the increment.
    """

    def __init__(self, config, grid, members, terms):
        """Cache per-member physical coefficients and Philox seeds.

        Parameters
        ----------
        config : Config
            Shared precision, time step in ps, and solver method.
        grid : SimulationGrid
            Periodic grid with spatial spacing in um.
        members : sequence of Config
            Per-member noise and physics settings.
        terms : sequence of Term
            Configured model terms; rate terms have coefficients in ps⁻¹.
        """
        self.xp = compute_engine.xp
        self.k_mask = None
        self.precision = config.solver.precision
        self.shape = grid.shape
        self.spacing = grid.spacing
        self.spatial_n = int(np.prod(grid.shape))
        self.dt_over_4v = config.solver.dt / (4 * float(np.prod(grid.spacing)))
        self.seeds = [int(member.noise.seed) for member in members]
        self.strength = np.asarray([member.noise.stochastic_strength for member in members])
        self.eta_hbar_over_m = np.asarray([
            abs(member.physics.kinetic_relaxation_eta) * member.physics.hbar / member.physics.m_eff
            for member in members
        ])
        self.rate_terms = any(term.category == "rate" for term in terms)
        method = config.solver.method
        self.stencil = ("spectral" if method in {"ip-rk4", "ifrk-fft-cuda", "ifrk4-fft-cuda"}
                        else config.solver.laplacian if method == "rk4-cuda" else "five-point")
        real_dtype = self.xp.float32 if self.precision == "single" else self.xp.float64
        self.k_sqrt = (self.xp.sqrt(self.xp.asarray(grid.k_squared, dtype=real_dtype))
                       if self.stencil == "spectral" else None)
        if compute_engine.use_gpu:
            self._kernel = self.xp.RawKernel(unit_complex_cuda_source(self.precision), "unit_complex_noise")
            dtype = self.xp.complex64 if self.precision == "single" else self.xp.complex128
            self._draw_buffer = self.xp.empty(self.shape, dtype=dtype)
            self._laplacian_buffers = {}

    def _draw(self, member, step, stream):
        """Return unit complex white noise for one member and stream.

        Parameters
        ----------
        member : int
            Batch member index.
        step : int
            Global accepted step counter.
        stream : int
            Independent Philox stream identifier.

        Returns
        -------
        array_like
            Complex array on the active backend, shape ``grid.shape``.
        """
        dtype = self.xp.complex64 if self.precision == "single" else self.xp.complex128
        if compute_engine.use_gpu:
            result = self._draw_buffer
            args = (result.view(self.xp.float32 if self.precision == "single" else self.xp.float64).ravel(),
                    np.uint64(self.seeds[member]), np.uint64(step), np.uint32(stream), np.int32(self.spatial_n))
            self._kernel(((self.spatial_n + 255) // 256,), (256,), args)
            return result
        words = philox4x32(counter_words(np.arange(self.spatial_n), step, stream), self.seeds[member])
        re, im = normal_pair(words, self.precision)
        return (re + 1j * im).astype(dtype).reshape(self.shape)

    def _laplacian_noise(self, member, component, step):
        """Factor the negative discrete Laplacian into white-noise edges.

        Parameters
        ----------
        member, component, step : int
            Batch, spinor component, and accepted step counters.

        Returns
        -------
        array_like
            Coloured complex field with covariance twice ``-L``.
        """
        xp = self.xp
        stream = 16 + 8 * component
        if self.stencil == "spectral":
            z = self._draw(member, step, stream)
            axes = tuple(range(-len(self.shape), 0))
            return xp.fft.ifftn(self.k_sqrt * xp.fft.fftn(z, axes=axes), axes=axes)
        if compute_engine.use_gpu:
            key = (member, component)
            if key not in self._laplacian_buffers:
                dtype = xp.complex64 if self.precision == "single" else xp.complex128
                self._laplacian_buffers[key] = xp.empty(self.shape, dtype=dtype)
            result = self._laplacian_buffers[key]
            result.fill(0)
        else:
            result = xp.zeros(self.shape, dtype=xp.complex64 if self.precision == "single" else xp.complex128)
        edges = [((-1,), self.spacing[-1], 0)]
        if len(self.shape) == 2:
            edges.append(((-2,), self.spacing[-2], 1))
        if self.stencil == "isotropic-9pt":
            h = self.spacing[-1]
            edges = [(axes, h / np.sqrt(2 / 3), index) for axes, _, index in edges]
            edges.extend([((-2, -1), h * np.sqrt(6), 2), ((-2, 1), h * np.sqrt(6), 3)])
        for axes, divisor, index in edges:
            z = self._draw(member, step, stream + index)
            if axes == (-2, 1):
                previous = xp.roll(z, (1, -1), axis=(-2, -1))
            else:
                previous = xp.roll(z, 1, axis=axes)
            result += (previous - z) / divisor
        return result

    def apply(self, model, state, step):
        """Add rate and kinetic noise after one accepted step and clear FFT cache.

        Parameters
        ----------
        model : Model
            Supplies rate terms and active reservoir density.
        state : SimulationState
            Mutable field with ``(batch, component, *space)`` axes.
        step : int
            Completed step index used by the existing Wigner increment.
        """
        field = state.field
        reservoir_fields = model.reservoir.get_state()
        active = model.reservoir.get_active_density(reservoir_fields)
        rate = (model.extra_population_noise_rate(field, reservoir_fields, state.t)
                if self.rate_terms else None)
        xp = self.xp
        for member in range(field.shape[0]):
            if self.strength[member] == 0:
                continue
            real_dtype = xp.float32 if self.precision == "single" else xp.float64
            prefactor = real_dtype(self.strength[member] * self.dt_over_4v)
            for component in range(field.shape[1]):
                if rate is not None:
                    z = self._draw(member, step, 8 + component)
                    local_rate = xp.asarray(rate[member, component], dtype=real_dtype)
                    field[member, component] += xp.sqrt(
                        xp.maximum(real_dtype(0), prefactor * local_rate)) * z
                if self.eta_hbar_over_m[member] != 0:
                    density = active if xp.ndim(active) == 0 else xp.broadcast_to(active, field.shape)[member, component]
                    density = xp.asarray(density, dtype=real_dtype)
                    z = self._laplacian_noise(member, component, step)
                    field[member, component] += xp.sqrt(xp.maximum(
                        real_dtype(0),
                        real_dtype(prefactor * self.eta_hbar_over_m[member]) * density)) * z
        state.invalidate_psi_k()
        if self.k_mask is not None:
            state.project_field(self.k_mask)
