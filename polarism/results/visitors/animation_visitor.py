"""Online animation visitor for polarism simulations.

Attach to a :class:`~polarism.results.results_manager.ResultsManager`.
Panel sources name registered result nodes; the manager delivers backend-native
arrays to the visitor.

Colour-range sampling
---------------------
Auto colour limits are derived from the first ``sample_frames`` frames.
For multi-pulse experiments where the condensate only appears after many
pulses this will saturate.  Set ``clim`` in each :class:`AnimationFieldSpec`
to override and avoid saturation.  A ``clim_margin`` fraction (default 10 %)
expands the sampled range as a safety buffer.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from polarism.compute_engine import compute_engine
from polarism.results.rendering.gpu_movie import (
    build_lut,
    render_panels,
)
from polarism.results.rendering.video_encoder import (
    VideoEncoder,
    create_encoder,
    output_extension_for,
    probe_nvenc_with_fallback,
)
from polarism.results.visitors.result_visitor import ResultVisitor

logger = logging.getLogger(__name__)


@dataclass
class AnimationFieldSpec:
    """Describe one false-colour panel in the rendered animation.

    Parameters
    ----------
    source : str
        Registered result-node name.
    cmap : str
        Matplotlib colormap name.
    clim : tuple of float or None
        Fixed ``(vmin, vmax)`` colour limits.  ``None`` → auto-sample from
        the first ``sample_frames`` frames.  **Set this for scientific
        accuracy when the field range changes significantly across the run.**
    label : str or None
        Optional title above the panel.

    Attributes
    ----------
    source : str
        Registered result-node name.
    cmap : str
        Matplotlib colormap name.
    clim : tuple[float, float] or None
        Fixed colour limits or None for sampled limits.
    label : str or None
        Optional title above the panel.
    """
    source: str
    cmap: str
    clim: tuple[float, float] | None = None
    label: str | None = None


class AnimationVisitor(ResultVisitor):
    """Stream simulation field frames to a video file during the simulation loop.

    Inherits from :class:`~polarism.results.visitors.result_visitor.ResultVisitor`
    so it can be attached to :class:`~polarism.results.results_manager.ResultsManager`
    and receive backend-native arrays without forcing a CPU conversion.

    Parameters
    ----------
    output_path : str
        Video output path.  The file extension may be replaced based on the
        selected encoder (e.g. ``.mp4`` → ``.mkv`` for ``ffv1``).
    panel_specs : list of AnimationFieldSpec
        Panels to render, left-to-right.
    fps : int
        Output frame rate.
    backend : str
        ``"auto"`` or ``"ffmpeg"``.
    encoder_name : str
        Preferred ffmpeg encoder (e.g. ``"h264_nvenc"``).
    sample_frames : int
        Number of frames to buffer before computing auto colour limits.
        Ignored when all panels have fixed ``clim``. Auto-limit sampling holds
        up to ``sample_frames`` host float32 copies per panel, costing about
        ``sample_frames × panel size × 4 bytes`` per panel.
    clim_margin : float
        Fraction by which to expand the sampled colour range on each side.
        Provides a safety buffer against per-frame maxima that slightly
        exceed the sampled maximum.
    log_every : int
        Print a progress line every this many encoded frames.


    Attributes
    ----------
    data_location : str
        ``"device"`` requests backend-native frame arrays.
    fatal_on_error : bool
        False lets animation failure leave the simulation running.
    member : int or None
        Selected zero-based sweep member.
    status : str
        Encoding status: 'running', 'failed', or 'ok'.
    error_message : str or None
        Failure description, if encoding was aborted.
    """

    data_location: str = "device"
    fatal_on_error: bool = False

    def __init__(
        self,
        output_path: str,
        panel_specs: list[AnimationFieldSpec],
        fps: int = 8,
        backend: str = "auto",
        encoder_name: str = "h264_nvenc",
        member: int | None = None,
        sample_frames: int = 50,
        clim_margin: float = 0.10,
        log_every: int = 50,
    ) -> None:
        """Configure panel rendering and delay encoder creation until frames arrive.

        Parameters
        ----------
        output_path : str
            Animation output path; encoder selection may change its extension.
        panel_specs : list[AnimationFieldSpec]
            Panel definitions in left-to-right render order.
        fps : int
            Encoded output frames per second; default 8.
        backend : str
            Encoder backend: 'auto' or 'ffmpeg'; default 'auto'.
        encoder_name : str
            Preferred video encoder name, such as 'h264_nvenc'.
        member : int or None
            Zero-based sweep member to display or animate; None keeps the full unbatched field.
        sample_frames : int
            Number of initial frames used for automatic colour limits; default 50.
        clim_margin : float
            Fractional margin added to each sampled colour range; default 0.10.
        log_every : int
            Encoded frames between progress messages; default 50.
        """
        self._output_path = output_path
        self._panel_specs = panel_specs
        self._fps = fps
        self._backend = backend
        self._encoder_name = encoder_name
        self.member = member
        self._sample_frames = sample_frames
        self._clim_margin = clim_margin
        self._log_every = log_every

        self._xp = compute_engine.xp
        self._luts: list[Any] = [build_lut(self._xp, spec.cmap) for spec in panel_specs]
        self._title_strip = None

        self._sample_buf: list[list[Any]] = []
        self._host_luts: list[Any] | None = None
        self._vmins: list[float] | None = None
        self._vmaxs: list[float] | None = None

        self._encoder: VideoEncoder | None = None
        self._resolved_encoder_name: str = encoder_name
        self._total_frames: int = 0
        self._t0_open: float | None = None

        self._t_render_total: float = 0.0
        self._t_write_total: float = 0.0

        self.status: str = "running"
        self.error_message: str | None = None

        logger.info(
            "AnimationVisitor: %d panels, fps=%d, backend=%s, encoder=%s, output=%s",
            len(panel_specs), fps, backend, encoder_name, output_path,
        )
        print(
            f"  [animation] {len(panel_specs)} panels  fps={fps}  "
            f"backend={backend}  encoder={encoder_name}",
            flush=True,
        )

    def needs(self, nodes: list) -> set[str]:
        """Return node names this visitor requires when used via ResultsManager.

        Parameters
        ----------
        nodes : list[ResultNode]
            Result nodes in manager order, with save/expose flags and unit metadata.

        Returns
        -------
        set[str]
            Names whose values must be computed for this visitor.
        """
        return {spec.source for spec in self._panel_specs}

    def validate_sources(self, nodes: list) -> None:
        """Reject panels whose source is absent from the manager's nodes."""
        missing = self.needs(nodes) - {node.name for node in nodes}
        if missing:
            raise ValueError(f"Unknown animation panel source(s): {', '.join(sorted(missing))}")

    def visit_all(self, nodes: list, t: float = 0.0, cached: dict | None = None, **context) -> None:
        """Receive pre-transformed device arrays from ResultsManager.

        ``cached`` maps node name → ``(field_device, reduced_device)``.
        The node's compute function has already transformed each field.

        Parameters
        ----------
        nodes : list[ResultNode]
            Result nodes in manager order, with save/expose flags and unit metadata.
        t : float or None
            Simulation time in ps; None omits time from animation progress output.
        cached : dict[str, tuple[array_like, object]] or None
            Previously computed node values; arrays may include a leading member axis.
        context : mapping
            Additional manager context; unused by this visitor.
        """
        if cached is None:
            return
        if not all(spec.source in cached for spec in self._panel_specs):
            return
        already_transformed = [cached[spec.source][0][self.member] if self.member is not None
                               else cached[spec.source][0] for spec in self._panel_specs]
        self._encode_frame(already_transformed, t=t)

    def _encode_frame(self, transformed: list[Any], t: float | None) -> None:
        """Encode a device frame or buffer host samples for auto limits."""
        if self._encoder is None:
            all_fixed = all(spec.clim is not None for spec in self._panel_specs)
            if all_fixed and not self._sample_buf:
                self._vmins = [spec.clim[0] for spec in self._panel_specs]
                self._vmaxs = [spec.clim[1] for spec in self._panel_specs]
                self._open_encoder(transformed)
                self._write_one(transformed)
                print("  [animation] first frame encoded", flush=True)
                return

            import numpy as np
            self._sample_buf.append([
                np.array(compute_engine.to_cpu(arr), dtype=np.float32, copy=True)
                for arr in transformed
            ])

            if len(self._sample_buf) >= self._sample_frames:
                self._vmins, self._vmaxs = self._stats_from_buffer()
                self._open_encoder(self._sample_buf[0])
                first = True
                for frame_arrays in self._sample_buf:
                    self._write_one(frame_arrays)
                    if first:
                        print("  [animation] first frame encoded", flush=True)
                        first = False
                self._sample_buf.clear()
            return

        t_r0 = time.monotonic()
        frame = render_panels(
            self._xp, transformed, self._luts, self._vmins, self._vmaxs,
            self._xp.asarray(self._title_strip) if self._title_strip is not None else None,
        )
        self._t_render_total += time.monotonic() - t_r0

        t_w0 = time.monotonic()
        self._encoder.write_frame(frame)
        self._t_write_total += time.monotonic() - t_w0
        self._total_frames += 1

        if self._total_frames % self._log_every == 0:
            elapsed = time.monotonic() - (self._t0_open or time.monotonic())
            fps_actual = self._total_frames / max(elapsed, 1e-6)
            t_str = f"  t={t:.1f} ps" if t is not None else ""
            print(
                f"  [animation] frame {self._total_frames}{t_str}  "
                f"{fps_actual:.1f} frames/s",
                flush=True,
            )

    def _stats_from_buffer(self) -> tuple[list[float], list[float]]:
        import numpy as np

        n = len(self._panel_specs)
        vmins: list[float] = [float("inf")] * n
        vmaxs: list[float] = [float("-inf")] * n
        for frame_arrays in self._sample_buf:
            for i, spec in enumerate(self._panel_specs):
                if spec.clim is not None:
                    vmins[i] = spec.clim[0]
                    vmaxs[i] = spec.clim[1]
                else:
                    finite = frame_arrays[i][np.isfinite(frame_arrays[i])]
                    if finite.size:
                        vmins[i] = min(vmins[i], float(np.nanmin(finite)))
                        vmaxs[i] = max(vmaxs[i], float(np.nanmax(finite)))
        for i in range(n):
            if not np.isfinite(vmins[i]) or not np.isfinite(vmaxs[i]):
                vmins[i], vmaxs[i] = 0.0, 1.0
                continue
            if vmaxs[i] <= vmins[i]:
                vmaxs[i] = vmins[i] + 1e-12
            if self._panel_specs[i].clim is None and self._clim_margin > 0.0:
                span = vmaxs[i] - vmins[i]
                vmins[i] -= self._clim_margin * span
                vmaxs[i] += self._clim_margin * span
        return vmins, vmaxs

    def _open_encoder(self, probe_transformed: list[Any]) -> None:
        width = sum(frame.shape[1] for frame in probe_transformed)
        if any(spec.label is not None for spec in self._panel_specs):
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
            import numpy as np

            figure = Figure(figsize=(width / 100, 0.32), dpi=100, facecolor="black")
            canvas = FigureCanvasAgg(figure)
            for index, spec in enumerate(self._panel_specs):
                figure.text((index + 0.5) / len(self._panel_specs), 0.5,
                            spec.label or spec.source, color="white", ha="center",
                            va="center", fontsize=12)
            canvas.draw()
            self._title_strip = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
        height = probe_transformed[0].shape[0] + (0 if self._title_strip is None else self._title_strip.shape[0])
        height += height % 2
        width += width % 2

        encoder, resolved = create_encoder(self._backend, self._encoder_name)
        encoder, resolved = probe_nvenc_with_fallback(encoder, resolved, width, height, self._fps)
        self._resolved_encoder_name = resolved
        ext = output_extension_for(resolved)
        path = Path(self._output_path)
        out_path = str(path.with_suffix(ext) if path.suffix else path.with_name(path.name + ext))
        self._output_path = out_path

        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        encoder.open(width, height, self._fps, out_path)
        self._encoder = encoder
        self._t0_open = time.monotonic()

        print(
            f"  [animation] encoder={resolved}  {width}×{height}  "
            f"fps={self._fps}  → {out_path}",
            flush=True,
        )
        logger.info(
            "Animation encoder opened: %s  %dx%d @ %d fps  %s",
            resolved, width, height, self._fps, out_path,
        )

    def _write_one(self, transformed: list[Any]) -> None:
        import numpy as np

        t_r0 = time.monotonic()
        host_frame = isinstance(transformed[0], np.ndarray)
        if host_frame and self._host_luts is None:
            self._host_luts = [np.asarray(compute_engine.to_cpu(lut)) for lut in self._luts]
        xp = np if host_frame else self._xp
        luts = self._host_luts if host_frame else self._luts
        strip = self._title_strip if host_frame or self._title_strip is None else self._xp.asarray(self._title_strip)
        frame = render_panels(
            xp, transformed, luts, self._vmins, self._vmaxs, strip,
        )
        self._t_render_total += time.monotonic() - t_r0
        t_w0 = time.monotonic()
        self._encoder.write_frame(frame)
        self._t_write_total += time.monotonic() - t_w0
        self._total_frames += 1

    def abort(self, exc: BaseException | None = None) -> None:
        """Best-effort encoder cleanup after a streaming failure.

        Terminates the ffmpeg subprocess without checking exit status.
        Sets :attr:`status` to ``"failed"`` and records the error message.
        Safe to call from an ``except`` block; never raises.

        Parameters
        ----------
        exc : BaseException or None
            Failure whose message is recorded, or None.
        """
        if exc is not None:
            self.error_message = str(exc)
        self.status = "failed"
        if self._encoder is not None:
            try:
                self._encoder.abort()
            except Exception:
                pass
            self._encoder = None
        self._sample_buf.clear()

    def finalize(self) -> None:
        """Flush buffered frames, close encoder, and report timing.

        Safe to call multiple times; idempotent after the first call.
        """
        try:
            self._finalize_frames()
        except Exception as exc:
            self.abort(exc)
            raise

    def _finalize_frames(self) -> None:
        if self._encoder is None and self._sample_buf:
            if self._vmins is None:
                self._vmins, self._vmaxs = self._stats_from_buffer()
            self._open_encoder(self._sample_buf[0])
            first = True
            for frame_arrays in self._sample_buf:
                self._write_one(frame_arrays)
                if first:
                    print("  [animation] first frame encoded", flush=True)
                    first = False
            self._sample_buf.clear()

        if self._encoder is None:
            if self.status != "failed":
                print("  [animation] no frames recorded; nothing to finalize", flush=True)
            return

        t_close0 = time.monotonic()
        self._encoder.close()
        self._encoder = None
        t_close = time.monotonic() - t_close0
        self.status = "ok"

        total_elapsed = time.monotonic() - (self._t0_open or time.monotonic())
        print(
            f"  [animation] finalized  {self._total_frames} frames  "
            f"render={self._t_render_total:.2f}s  "
            f"write={self._t_write_total:.2f}s  "
            f"close={t_close:.2f}s  "
            f"total={total_elapsed:.2f}s  "
            f"→ {self._output_path}",
            flush=True,
        )
        logger.info(
            "Animation finalized: %d frames, render=%.2fs, write=%.2fs, "
            "close=%.2fs, output=%s",
            self._total_frames, self._t_render_total, self._t_write_total,
            t_close, self._output_path,
        )
