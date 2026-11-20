"""Correlation functions derived from linear accumulated moments."""
from __future__ import annotations

import numpy as np


def _module(value):
    return __import__("cupy") if hasattr(value, "__cuda_array_interface__") else np


def g1(n_k, *, ndim=None):
    """Estimate spatial first-order coherence from momentum density.

    The inverse Fourier transform of n(k) gives G1(Δr). Dividing by G1(0)
    gives g1(Δr), which is zero when G1(0) is negligible. Zero separation
    lies at the center of the returned spatial axes.

    Parameters
    ----------
    n_k : numpy.ndarray or cupy.ndarray
        FFT-shifted momentum density n(k), in µm**ndim. One or two spatial
        frequency axes are last; leading axes index samples or components.
    ndim : int or None
        Number of trailing spatial axes, 1 or 2. None uses the smaller of
        the array rank and 2.

    Returns
    -------
    numpy.ndarray or cupy.ndarray
        Centered complex coherence with the same shape as ``n_k``;
        dimensionless, with unit value at zero lag when G1(0) is nonzero.
    """
    xp = _module(n_k)
    n_k = xp.asarray(n_k)
    spatial_axes = tuple(range(-(ndim or min(n_k.ndim, 2)), 0))
    correlation = xp.fft.ifftn(xp.fft.ifftshift(n_k, axes=spatial_axes), axes=spatial_axes)
    origin = xp.asarray(correlation[(...,) + (0,) * len(spatial_axes)])
    denominator = xp.where(xp.abs(origin) > 1e-30, origin, 1)
    return xp.fft.fftshift(xp.where(xp.abs(origin)[(...,) + (None,) * len(spatial_axes)] > 1e-30,
                                     correlation / denominator[(...,) + (None,) * len(spatial_axes)], 0),
                           axes=spatial_axes)


def g2(mean, squared_mean):
    """Normalize the second density moment to obtain local coherence.

    The estimator is g2(0) = <n²> / <n>², where the inputs are accumulated
    density moments. Values with negligible mean density are set to zero.

    Parameters
    ----------
    mean : numpy.ndarray or cupy.ndarray
        Mean local density <n>, in µm**(-ndim), with spatial axes and
        optional leading batch or component axes.
    squared_mean : numpy.ndarray or cupy.ndarray
        Mean squared local density <n²>, in µm**(-2*ndim), with shape
        broadcastable against ``mean``.

    Returns
    -------
    numpy.ndarray or cupy.ndarray
        Real dimensionless array with the broadcast shape of the moments;
        zero where ``mean <= 1e-30``.
    """
    xp = _module(mean)
    mean = xp.asarray(mean)
    squared_mean = xp.asarray(squared_mean)
    return xp.where(mean > 1e-30, squared_mean / xp.maximum(mean * mean, 1e-60), 0)
