"""Backend selection for NumPy and CuPy arrays."""
import sys
from typing import Any, Union

import numpy as np

from polarism.config.simulation_parameters import ComputeEngineParameters

try:
    import cupy as cp

    CUPY_AVAILABLE = True
except ImportError:
    cp = None
    CUPY_AVAILABLE = False


def has_cuda_device() -> bool:
    """Probe whether the installed CuPy runtime can see a CUDA device.

    Returns
    -------
    bool
        True when at least one device is visible; runtime failures yield False.
    """
    if not CUPY_AVAILABLE:
        return False
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def has_full_rate_fp64(major: int, minor: int) -> bool:
    """Classify NVIDIA compute capabilities with full rate FP64 support.

    Parameters
    ----------
    major : int
        Major CUDA compute capability number.
    minor : int
        Minor CUDA compute capability number.

    Returns
    -------
    bool
        Whether the capability belongs to the listed full rate architectures.
    """
    return (major, minor) in {(6, 0), (7, 0), (8, 0), (9, 0), (10, 0)}


class ComputeEngine:
    """Hold the selected array backend for computation and transfers.

    Attributes
    ----------
    xp : module
        Active NumPy or CuPy array module.
    use_gpu : bool
        Whether the active backend is CuPy.
    config : ComputeEngineParameters or None
        Last requested backend configuration, if configured.
    """
    xp: Any
    use_gpu: bool
    config: ComputeEngineParameters | None

    def __init__(self):
        """Set the default backend to NumPy."""
        self.xp = np
        self.use_gpu = False
        self.config = None

    def configure(self, config: ComputeEngineParameters):
        """Select NumPy or the requested CUDA device, falling back to NumPy.

        Parameters
        ----------
        config : ComputeEngineParameters
            Backend selection and zero-based CUDA device index.

        Raises
        ------
        ValueError
            If a CUDA device is available but the requested index is invalid.
        """
        self.config = config
        if self.config.use_gpu:
            if CUPY_AVAILABLE:
                if has_cuda_device():
                    count = cp.cuda.runtime.getDeviceCount()
                    if not 0 <= config.gpu_device < count:
                        raise ValueError(
                            f"compute_engine.gpu_device={config.gpu_device} is out of "
                            f"range; {count} CUDA device(s) visible"
                        )
                    cp.cuda.Device(config.gpu_device).use()
                    self.xp = cp
                    self.use_gpu = True
                else:
                    sys.stderr.write(
                        "ComputeEngineParameters.use_gpu=True was requested but no CUDA "
                        "device is available; falling back to CPU (NumPy).\n"
                    )
                    self.xp = np
                    self.use_gpu = False
            else:
                sys.stderr.write(
                    "ComputeEngineParameters.use_gpu=True was requested but CuPy is not "
                    "installed; falling back to CPU (NumPy).\n"
                )
                self.xp = np
                self.use_gpu = False
        else:
            self.xp = np
            self.use_gpu = False

    def to_gpu(self, array: Union[np.ndarray, Any]) -> Union[np.ndarray, Any]:
        """Convert input to an array on the active backend.

        Parameters
        ----------
        array : array_like
            Input values, in their existing units and shape.

        Returns
        -------
        ndarray
            NumPy or CuPy array with the input shape and units.
        """
        return self.xp.asarray(array)

    def to_cpu(self, value: Any) -> np.ndarray:
        """Copy device values to host memory or coerce host values.

        Parameters
        ----------
        value : array_like or scalar
            Value in any units; its shape is retained.

        Returns
        -------
        numpy.ndarray
            Host array with the same shape and physical units as ``value``.
        """
        if self.use_gpu and CUPY_AVAILABLE:
            if isinstance(value, cp.ndarray):
                return value.get()
            if hasattr(value, "get"):
                return np.asarray(value.get())

        if isinstance(value, (int, float, complex)):
            return np.array(value)

        return np.asarray(value)


compute_engine = ComputeEngine()
