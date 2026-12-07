"""Correlation functions derived from linear accumulated moments."""
from __future__ import annotations

import numpy as np


def _module(value):
    return __import__("cupy") if hasattr(value, "__cuda_array_interface__") else np


def g1(n_k, *, ndim):
    """Estimate spatial first-order coherence from momentum density.

    The inverse Fourier transform of n(k) gives G1(Δr). Dividing by G1(0)
    gives g1(Δr). This spatially averaged estimator assumes approximately
    homogeneous density; an inhomogeneous envelope reduces coherence even for
    a coherent field. Zero separation lies at the center of the lag axes.
    A nonpositive corrected mean density gives NaN. Values near the noise
    floor are unreliable.

    Parameters
    ----------
    n_k : numpy.ndarray or cupy.ndarray
        FFT-shifted momentum density n(k), in µm**ndim. One or two spatial
        frequency axes are last; leading axes index samples or components.
    ndim : int
        Required number of trailing spatial axes, 1 or 2.

    Returns
    -------
    numpy.ndarray or cupy.ndarray
        Centered complex coherence with the same shape as ``n_k``;
        dimensionless, with unit value at zero lag when G1(0) is positive.
    """
    xp = _module(n_k)
    n_k = xp.asarray(n_k)
    if ndim not in (1, 2) or ndim > n_k.ndim:
        raise ValueError("ndim must be 1 or 2 and no greater than the array rank")
    spatial_axes = tuple(range(-ndim, 0))
    correlation = xp.fft.ifftn(xp.fft.ifftshift(n_k, axes=spatial_axes), axes=spatial_axes)
    origin = xp.asarray(correlation[(...,) + (0,) * len(spatial_axes)])
    valid = origin.real > 0
    denominator = xp.where(valid, origin, 1)
    return xp.fft.fftshift(xp.where(valid[(...,) + (None,) * len(spatial_axes)],
                                     correlation / denominator[(...,) + (None,) * len(spatial_axes)],
                                     xp.nan),
                           axes=spatial_axes)


def g2(mean, squared_mean):
    """Normalize the second density moment to obtain local coherence.

    The estimator is g2(0) = <n²> / <n>², where the inputs are accumulated
    density moments. Nonpositive corrected mean density gives NaN; values
    near the noise floor are unreliable.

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
        NaN where ``mean <= 0``.
    """
    xp = _module(mean)
    mean = xp.asarray(mean)
    squared_mean = xp.asarray(squared_mean)
    return xp.where(mean > 0, squared_mean / xp.where(mean > 0, mean * mean, 1), xp.nan)
