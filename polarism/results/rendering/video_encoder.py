"""Video encoder abstraction for online animation streaming.

FFmpeg streams raw RGB frames to the selected encoder. An unusable H.264
NVENC encoder falls back to a supported CPU encoder after a frame-size probe.

stderr is never read via subprocess.PIPE during streaming to avoid deadlock;
a TemporaryFile is used instead and its tail is surfaced on encoder failure."""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import warnings
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_ENCODER_FLAGS: dict[str, list[str]] = {
    "h264_nvenc": ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr",
                   "-b:v", "6M", "-maxrate", "12M", "-pix_fmt", "yuv420p"],
    "hevc_nvenc": ["-c:v", "hevc_nvenc", "-preset", "p4", "-rc", "vbr",
                   "-b:v", "8M", "-maxrate", "16M", "-pix_fmt", "yuv420p"],
    "libx264rgb": ["-c:v", "libx264rgb", "-preset", "fast", "-crf", "0",
                   "-pix_fmt", "rgb24"],
    "libx264":    ["-c:v", "libx264", "-preset", "fast", "-crf", "12",
                   "-pix_fmt", "yuv444p"],
    "ffv1":       ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "rgb24"],
    "mpeg4":      ["-c:v", "mpeg4", "-q:v", "1", "-bf", "0", "-pix_fmt", "yuv420p"],
}

_ENCODER_EXTENSION: dict[str, str] = {
    "h264_nvenc": ".mp4",
    "hevc_nvenc": ".mp4",
    "libx264rgb": ".mp4",
    "libx264":    ".mp4",
    "ffv1":       ".mkv",
    "mpeg4":      ".mp4",
}

_CPU_FALLBACK_ORDER = ["libx264rgb", "libx264", "ffv1", "mpeg4"]


class VideoEncoder(ABC):
    """Abstract video encoder interface."""

    @abstractmethod
    def open(self, width: int, height: int, fps: int, output_path: str) -> None:
        """Open the encoder for writing frames of the given shape.

        Parameters
        ----------
        width : int
            int; encoded frame width in pixels.
        height : int
            int; encoded frame height in pixels.
        fps : int
            int; output frame rate in frames per second.
        output_path : str
            str; destination video file path."""

    @abstractmethod
    def write_frame(self, frame: Any) -> None:
        """Write one uint8 RGB frame (NumPy or CuPy array, shape H×W×3).

        Parameters
        ----------
        frame : Any
            array; RGB uint8 pixels with shape (height, width, 3)."""

    @abstractmethod
    def close(self) -> None:
        """Flush, finalize, and close the encoder."""

    def abort(self) -> None:
        """Force-close the encoder without checking exit status.

        Called after a streaming failure to ensure the subprocess is
        terminated.  Implementations must not raise."""


class FFmpegRawVideoEncoder(VideoEncoder):
    """FFmpeg subprocess encoder fed via rawvideo pipe.

    Pinned host memory is allocated when CuPy is active so that D2H copies
    use DMA rather than pageable transfer.  ``stderr`` is routed to a
    TemporaryFile to prevent pipe-buffer deadlocks during long writes."""

    def __init__(self, encoder_name: str, ffmpeg_bin: str) -> None:
        """Initialize public state and configure result processing.

        Parameters
        ----------
        encoder_name : str
            str; FFmpeg encoder identifier, such as h264_nvenc or libx264.
        ffmpeg_bin : str
            FFmpeg executable path."""
        self._encoder_name = encoder_name
        self._ffmpeg = ffmpeg_bin
        self._proc: subprocess.Popen | None = None
        self._stderr_file: Any = None
        self._pinned_buf: np.ndarray | None = None
        self._pinned_registered = False
        self._output_path = ""

    def open(self, width: int, height: int, fps: int, output_path: str) -> None:
        """Start FFmpeg raw RGB streaming to the destination video.

        Parameters
        ----------
        width : int
            int; encoded frame width in pixels.
        height : int
            int; encoded frame height in pixels.
        fps : int
            int; output frame rate in frames per second.
        output_path : str
            str; destination video file path."""
        self._output_path = output_path
        flags = _ENCODER_FLAGS.get(
            self._encoder_name,
            ["-c:v", self._encoder_name, "-pix_fmt", "yuv420p"],
        )
        cmd = [
            self._ffmpeg, "-y",
            "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "pipe:0",
            *flags,
            output_path,
        ]
        self._stderr_file = tempfile.TemporaryFile()
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self._stderr_file)

        self._pinned_buf = np.empty((height, width, 3), dtype=np.uint8)
        try:
            import cupy as cp
            cp.cuda.runtime.hostRegister(
                self._pinned_buf.ctypes.data, self._pinned_buf.nbytes, 0
            )
            self._pinned_registered = True
        except Exception:
            self._pinned_registered = False

    def write_frame(self, frame: Any) -> None:
        """Stream one RGB frame to the active encoder.

        Parameters
        ----------
        frame : Any
            array; RGB uint8 pixels with shape (height, width, 3).

        Raises
        ------
        RuntimeError
            When the encoder cannot start or complete the requested operation."""
        if self._proc is None:
            raise RuntimeError("Encoder not opened")
        if hasattr(frame, "get"):
            if self._pinned_buf is not None:
                frame.get(out=self._pinned_buf)
                buf = self._pinned_buf
            else:
                buf = frame.get()
        else:
            buf = np.asarray(frame)
        try:
            self._proc.stdin.write(memoryview(buf))
        except BrokenPipeError:
            self._proc.stdin.close()
            self._proc.wait()
            tail = self._stderr_tail()
            raise RuntimeError(
                f"ffmpeg terminated unexpectedly during streaming to {self._output_path}.\n"
                f"stderr: {tail}"
            )

    def close(self) -> None:
        """Wait for FFmpeg to finish and release encoder resources.

        Raises
        ------
        RuntimeError
            If FFmpeg exits unsuccessfully."""
        if self._proc is None:
            return
        if self._pinned_registered and self._pinned_buf is not None:
            try:
                import cupy as cp
                cp.cuda.runtime.hostUnregister(self._pinned_buf.ctypes.data)
            except Exception:
                pass
        self._proc.stdin.close()
        self._proc.wait()
        tail = self._stderr_tail()
        ret = self._proc.returncode
        if self._stderr_file is not None:
            self._stderr_file.close()
        self._proc = None
        if ret != 0:
            raise RuntimeError(
                f"ffmpeg exited with code {ret} for {self._output_path}.\n"
                f"stderr: {tail}"
            )

    def abort(self) -> None:
        """Stop an active encoder after a streaming failure."""
        if self._proc is None:
            return
        if self._pinned_registered and self._pinned_buf is not None:
            try:
                import cupy as cp
                cp.cuda.runtime.hostUnregister(self._pinned_buf.ctypes.data)
            except Exception:
                pass
        try:
            self._proc.stdin.close()
        except Exception:
            pass
        try:
            self._proc.wait(timeout=5)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
        if self._stderr_file is not None:
            try:
                self._stderr_file.close()
            except Exception:
                pass
        self._proc = None

    def _stderr_tail(self, max_bytes: int = 4096) -> str:
        if self._stderr_file is None:
            return ""
        try:
            self._stderr_file.seek(0, os.SEEK_END)
            size = self._stderr_file.tell()
            self._stderr_file.seek(max(0, size - max_bytes))
            return self._stderr_file.read().decode(errors="replace")
        except Exception:
            return ""


def _resolve_ffmpeg() -> str:
    explicit = os.environ.get("FFMPEG_BIN")
    if explicit:
        return explicit
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise RuntimeError(
        "ffmpeg binary not found. Set FFMPEG_BIN to its path."
    )


def _available_encoders(ffmpeg_bin: str) -> set[str]:
    result = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-encoders"],
        capture_output=True, text=True, check=False,
    )
    encoders: set[str] = set()
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith("V"):
            encoders.add(parts[1])
    return encoders


def output_extension_for(encoder_name: str) -> str:
    """Return the recommended file extension for *encoder_name*.

    Parameters
    ----------
    encoder_name : str
        str; FFmpeg encoder identifier, such as h264_nvenc or libx264.

    Returns
    -------
    str
        recommended video suffix, default .mp4."""
    return _ENCODER_EXTENSION.get(encoder_name, ".mp4")


def create_encoder(
    backend: str = "auto",
    encoder_name: str = "h264_nvenc",
    ffmpeg_bin: str | None = None,
) -> tuple[VideoEncoder, str]:
    """Select and instantiate an available FFmpeg encoder.

    Parameters
    ----------
    backend : str
        ``"auto"`` or ``"ffmpeg"``.
    encoder_name : str
        str; FFmpeg encoder identifier, such as h264_nvenc or libx264.
    ffmpeg_bin : str | None
        str or None; FFmpeg executable path; None resolves FFMPEG_BIN or PATH.

    Returns
    -------
    tuple[VideoEncoder, str]
        encoder instance and selected FFmpeg encoder name.

    Raises
    ------
    RuntimeError
        If FFmpeg is unavailable or has no supported encoder.
    ValueError
        If the backend name is unknown."""
    if backend == "pynvvideocodec":
        raise RuntimeError(
            "Animation backend 'pynvvideocodec' is not yet implemented. "
            "Use backend='auto' or backend='ffmpeg'."
        )
    if backend not in {"auto", "ffmpeg"}:
        raise ValueError(f"Unknown animation backend: {backend!r}")

    resolved_ffmpeg = ffmpeg_bin or _resolve_ffmpeg()
    available = _available_encoders(resolved_ffmpeg)

    if encoder_name in available:
        chosen = encoder_name
    else:
        chosen = next((e for e in _CPU_FALLBACK_ORDER if e in available), None)
        if chosen is None:
            raise RuntimeError(
                f"No supported ffmpeg encoder found. "
                f"Requested '{encoder_name}'. "
                f"Available: {', '.join(sorted(available)) or '<none>'}"
            )
        logger.warning(
            "Encoder '%s' not available in ffmpeg; falling back to '%s'.",
            encoder_name, chosen,
        )
        warnings.warn(
            f"Animation encoder '{encoder_name}' not available; "
            f"falling back to '{chosen}' (CPU encoding, slower).",
            RuntimeWarning,
            stacklevel=2,
        )

    return FFmpegRawVideoEncoder(chosen, resolved_ffmpeg), chosen


def probe_nvenc_with_fallback(
    encoder: VideoEncoder, name: str, width: int, height: int, fps: int,
) -> tuple[VideoEncoder, str]:
    """Probe H.264 NVENC at the output size and select a working CPU fallback."""
    if name != "h264_nvenc" or not isinstance(encoder, FFmpegRawVideoEncoder):
        return encoder, name
    ffmpeg_bin = encoder._ffmpeg
    available = _available_encoders(ffmpeg_bin)

    def probe(candidate: str) -> bool:
        command = [
            ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
            "-i", "pipe:0", "-frames:v", "1", *_ENCODER_FLAGS[candidate],
            "-f", "null", "-",
        ]
        result = subprocess.run(
            command, input=bytes(width * height * 3), capture_output=True,
            check=False,
        )
        return result.returncode == 0

    if probe(name):
        return encoder, name
    for candidate in _CPU_FALLBACK_ORDER:
        if candidate in available and probe(candidate):
            logger.warning("Encoder '%s' failed the frame-size probe; falling back to '%s'.", name, candidate)
            warnings.warn(
                f"Animation encoder '{name}' failed the frame-size probe; "
                f"falling back to '{candidate}' (CPU encoding, slower).",
                RuntimeWarning, stacklevel=2,
            )
            return FFmpegRawVideoEncoder(candidate, ffmpeg_bin), candidate
    raise RuntimeError(f"No usable CPU encoder available after {name} probe failed")
