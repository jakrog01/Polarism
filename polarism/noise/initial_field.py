"""Initial wavefunction generation for the polariton GPE."""
from __future__ import annotations

from typing import Optional

import numpy as np


def make_initial_psi(
    xp,
    shape: tuple[int, ...],
    spacing: tuple[float, ...],
    eps: float,
    mode: str = "complex_gaussian_zero_mean",
    k_cutoff_um: Optional[float] = None,
    seed: Optional[int] = None,
    cdtype=None,
    rdtype=None,
    stream: int = 0,
):
    """Generate the initial wavefunction for a polariton GPE simulation.

    Parameters
    ----------
    xp : module
        Compute backend (numpy or cupy).
    shape : tuple[int, ...]
        Spatial shape in array axis order.
    eps : float
        Target RMS amplitude of the initial wavefunction.
    mode : str
        Initialisation mode.  One of:

        ``'none'``
            Exactly zero initial field.

        ``'legacy_positive_uniform'``
            Uniform [0, 1) real and imaginary parts, scaled by *eps*.
            Reproduces the pre-refactor behaviour exactly.

        ``'complex_gaussian_zero_mean'``
            Zero-mean complex Gaussian, RMS-normalised to *eps*.

        ``'filtered_complex_gaussian'``
            Zero-mean complex Gaussian low-pass filtered in k-space to
            ``|k| <= k_cutoff_um``, then mean-subtracted and RMS-renormalised
            to *eps*.  Requires *k_cutoff_um*.
    spacing : tuple[float, ...]
        Spatial spacing in array axis order.
    k_cutoff_um : float or None
        Low-pass cutoff ``|k|`` in rad/um.  Required when
        ``mode='filtered_complex_gaussian'``; ignored otherwise.
    seed : int or None
        RNG seed.  ``None`` → non-deterministic.  Random draws always come
        from NumPy on the host and are then copied to *xp*, so the same seed
        gives the same noise on CPU and GPU.
    stream : int
        Independent initial-field stream. Zero preserves the scalar sequence.
    cdtype : dtype or None
        Target complex dtype.  Defaults to ``xp.complex128``.
    rdtype : dtype or None
        Working real dtype.  Defaults to ``xp.float64``.

    Returns
    -------
    psi : array, shape ``shape``, dtype cdtype
        Initial complex field with RMS amplitude ``eps`` except in ``none``
        and the legacy uniform mode; field units follow ``eps``.

    Raises
    ------
    ValueError
        If the mode is unknown, the filtered mode has no cutoff, or the
        cutoff leaves too few Fourier modes for a nonzero field.
    """
    if cdtype is None:
        cdtype = xp.complex128
    if rdtype is None:
        rdtype = xp.float64

    if mode == "none":
        return xp.zeros(shape, dtype=cdtype)

    rng = np.random.default_rng(seed if stream == 0 or seed is None
                                else np.random.SeedSequence([seed, stream]))

    if mode == "legacy_positive_uniform":
        psi = eps * (
            xp.asarray(rng.random(shape, dtype=rdtype))
            + 1j * xp.asarray(rng.random(shape, dtype=rdtype))
        )
        return psi.astype(cdtype)

    if mode == "complex_gaussian_zero_mean":
        if np.prod(shape) < 2 and eps != 0:
            raise ValueError("complex_gaussian_zero_mean requires at least two cells")
        re = xp.asarray(rng.standard_normal(shape).astype(rdtype))
        im = xp.asarray(rng.standard_normal(shape).astype(rdtype))
        psi = re + 1j * im
        psi -= xp.mean(psi)
        rms = float(xp.sqrt(xp.mean(xp.abs(psi) ** 2)))
        if rms < 1e-30:
            rms = 1.0
        return ((eps / rms) * psi).astype(cdtype)

    if mode == "filtered_complex_gaussian":
        if k_cutoff_um is None:
            raise ValueError(
                "noise.initial='filtered_complex_gaussian' requires noise.initial_k_cutoff_um to be set."
            )
        re = xp.asarray(rng.standard_normal(shape).astype(rdtype))
        im = xp.asarray(rng.standard_normal(shape).astype(rdtype))
        psi = (re + 1j * im).astype(xp.complex128)

        frequencies = [2.0 * xp.pi * xp.fft.fftfreq(n, d=d)
                       for n, d in zip(shape, spacing)]
        if len(shape) == 2:
            ky, kx = frequencies
            KX, KY = xp.meshgrid(kx, ky)
            k_r = xp.sqrt(KX ** 2 + KY ** 2)
        else:
            k_r = xp.abs(frequencies[0])

        psi_k = xp.fft.fft2(psi) if len(shape) == 2 else xp.fft.fft(psi)
        n_modes_inside = int(xp.sum(k_r <= k_cutoff_um))
        if n_modes_inside <= 1:
            raise ValueError(
                f"noise.initial_k_cutoff_um={k_cutoff_um} admits only the DC bin on this grid "
                f"(spacing={spacing}). Increase the cutoff or use a finer grid."
            )
        psi_k = psi_k * (k_r <= k_cutoff_um)
        psi = xp.fft.ifft2(psi_k) if len(shape) == 2 else xp.fft.ifft(psi_k)

        psi -= xp.mean(psi)
        rms = float(xp.sqrt(xp.mean(xp.abs(psi) ** 2)))
        if rms < 1e-30:
            raise ValueError(
                f"filtered_complex_gaussian produced a near-zero wavefunction after "
                f"low-pass filtering (rms={rms:.3g}). noise.initial_k_cutoff_um={k_cutoff_um} "
                "is too small for this grid; increase it or use a finer grid."
            )
        return ((eps / rms) * psi).astype(cdtype)

    raise ValueError(
        f"Unknown noise.initial '{mode}'. "
        "Valid values: 'none', 'legacy_positive_uniform', 'complex_gaussian_zero_mean', "
        "'filtered_complex_gaussian'."
    )
