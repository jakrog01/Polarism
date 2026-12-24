"""Device-side accumulated observables and their registry."""
from __future__ import annotations

from dataclasses import dataclass
import warnings

from polarism.analysis import g1, g2
from polarism.compute_engine import compute_engine
from polarism.registry import Registry


@dataclass(frozen=True)
class AccumulatedResult:
    """One finalized accumulated array and its axis metadata.

    Attributes
    ----------
    name : str
        Stable key used to select and save this observable.
    value : array
        Finalized observable values on the active array backend.
    dims : tuple[str, ...]
        Axis names in array order, including member and component when present.
    units : str
        Required physical-units string for saved values and plot labels;
        use an empty string for dimensionless values.
    label : str or None
        Human-readable plot label; empty or None uses the result name.
    wigner_corrected : bool
        Whether vacuum half-quanta were subtracted from this estimate.
    linear : bool
        Whether sample-weighted averaging across sweep members is valid, subject
        to matching coordinate axes for spectra."""
    name: str
    value: object
    dims: tuple[str, ...]
    units: str
    label: str = ""
    wigner_corrected: bool = False
    linear: bool = False


available_accumulators: Registry[type] = Registry("accumulator")


def register_accumulator(name: str):
    """Register an accumulator class under a configuration name.

    Parameters
    ----------
    name : str
        str; registry key or result name.

    Returns
    -------
    callable
        class decorator registering the configured accumulator name."""
    return available_accumulators.register(name)


class Accumulator:
    """Base class for scheduled device-side accumulators.

    Attributes
    ----------
    parameter_keys : frozenset[str]
        Accepted configuration keys for this accumulator.
    controller : SimulationController
        Owning simulation, including grid, state, and physics configuration.
    xp : module
        NumPy or CuPy backend used for all accumulation arrays.
    samples : int
        Number of sampled time points.
    t_first : float or None
        First sampled simulation time in ps.
    t_last : float or None
        Most recent sampled simulation time in ps.
    start : float
        First eligible sampling time in ps.
    stop : float or None
        Last eligible sampling time in ps, if bounded.
    every : float or None
        Requested sample interval in ps; None uses the run schedule.
    ndim : int
        Number of spatial dimensions, one or two.
    dims : tuple[str, ...]
        Axis names in array order, including member and component when present.
    shape : tuple[int, ...]
        Observable array shape, with optional member and component axes followed by spatial axes.
    wigner_corrected : bool
        Whether vacuum half-quanta were subtracted from this estimate.
    cell : float
        Spatial cell length or area in µm or µm².
    cells : int
        Number of spatial grid cells.
    delta : array
        Broadcast Wigner vacuum density correction in µm^-ndim.
    strength : array
        Broadcast dimensionless Wigner noise strength per grid cell."""
    name = ""
    parameter_keys: frozenset[str] = frozenset()

    def __init__(self, controller, *, start=0.0, stop=None, every=None, **params):
        """Initialize public state and configure result processing.

        Parameters
        ----------
        controller : SimulationController
            simulation and grid configuration, state, and model.
        start : float
            first eligible sample time in ps; default 0.
        stop : float or None
            last eligible sample time in ps; None leaves it unbounded.
        every : float or None
            sampling interval in ps; None uses the run schedule.
        params : mapping
            additional accumulator options, rejected by the base class.

        Raises
        ------
        ValueError
            When the requested result is unavailable or its arguments are invalid."""
        if params:
            raise ValueError(f"Unknown {self.name} parameters: {sorted(params)}")
        self.controller = controller
        self.xp = compute_engine.xp
        self.samples = 0
        self.t_first = None
        self.t_last = None
        self.start = start
        self.stop = stop
        self.every = every
        self.ndim = controller.grid.ndim
        self.dims = ((("member",) if controller.state.batched else ())
                     + (("component",) if controller.state.components == 2 else ())
                     + (("y", "x") if self.ndim == 2 else ("x",)))
        self.shape = controller.state.psi.shape
        self.wigner_corrected = controller.cfg.noise.enabled and controller.cfg.noise.stochastic == "wigner"
        cell = 1.0
        for spacing in controller.grid.spacing:
            cell *= spacing
        self.cell = cell
        self.cells = 1
        for size in controller.grid.shape:
            self.cells *= size
        members = controller._member_configs or [controller.cfg]
        strengths = [member.noise.stochastic_strength if member.noise.enabled and
                     member.noise.stochastic == "wigner" else 0.0 for member in members]
        self.delta = self.xp.asarray(strengths, dtype=self.xp.float64).reshape(
            ((len(strengths),) + (1,) * (len(self.shape) - 1)) if controller.state.batched
            else (1,) * len(self.shape)) / cell
        self.strength = self.delta * cell
        if controller.cfg.solver.k_max_um is not None:
            self.delta *= int(self.xp.count_nonzero(controller.solver.k_mask)) / self.cells

    def update(self, state, t) -> None:
        """Accumulate one sample using device operations only.

        Parameters
        ----------
        state : SimulationState
            device field state at the sample time.
        t : float
            simulation time in ps.

        Raises
        ------
        NotImplementedError
            When the abstract operation has no implementation."""
        raise NotImplementedError

    def _sampled(self, t):
        if self.samples == 0:
            self.t_first = t
        self.t_last = t
        self.samples += 1

    def state_dict(self) -> dict:
        """Return raw array sums and common sampling metadata.

        Returns
        -------
        dict
            sample metadata and device sums for checkpointing."""
        return {"samples": self.samples, "t_first": self.t_first, "t_last": self.t_last}

    def load_state_dict(self, values) -> None:
        """Restore common sampling metadata.

        Parameters
        ----------
        values : mapping
            saved sample counts, times, and backend arrays."""
        self.samples = int(values["samples"])
        self.t_first = values["t_first"]
        self.t_last = values["t_last"]

    def results(self) -> list[AccumulatedResult]:
        """Return normalized results after the run.

        Raises
        ------
        NotImplementedError
            When the abstract operation has no implementation."""
        raise NotImplementedError


@register_accumulator("momentum-distribution")
class MomentumDistribution(Accumulator):
    """Accumulate the per-mode particle number and first-order correlation.

    Attributes
    ----------
    sum_k : array
        Sum of squared unnormalized spatial FFT amplitudes at each mode."""
    name = "momentum-distribution"

    def __init__(self, controller, **params):
        """Initialize public state and configure result processing.

        Parameters
        ----------
        controller : SimulationController
            simulation and grid configuration, state, and model.
        params : mapping
            additional accumulator options, rejected by the base class."""
        super().__init__(controller, **params)
        self.sum_k = self.xp.zeros(self.shape, dtype=self.xp.float64)

    def update(self, state, t) -> None:
        """Add a scheduled field sample.

        Parameters
        ----------
        state : SimulationState
            device field state at the sample time.
        t : float
            simulation time in ps."""
        axes = tuple(range(-self.ndim, 0))
        field_k = state.field_k if self.controller.cfg.solver.k_max_um is not None else None
        if field_k is None:
            field_k = self.xp.fft.fftn(state.field, axes=axes)
        public = field_k if state.batched else field_k[0]
        if state.components == 1:
            public = public[:, 0] if state.batched else public[0]
        real = public.real.astype(self.xp.float64, copy=False)
        imag = public.imag.astype(self.xp.float64, copy=False)
        self.sum_k += real * real + imag * imag
        self._sampled(t)

    def state_dict(self):
        """Capture sample counts and raw device sums for checkpointing.

        Returns
        -------
        dict
            sample metadata and device sums for checkpointing."""
        return {**super().state_dict(), "sum_k": self.sum_k}

    def load_state_dict(self, values):
        """Restore sample metadata and accumulated backend arrays.

        Parameters
        ----------
        values : mapping
            saved sample counts, times, and backend arrays."""
        super().load_state_dict(values)
        self.sum_k = self.xp.asarray(values["sum_k"], dtype=self.xp.float64)

    def results(self):
        """Finalize accumulated estimates with their normalization and units.

        Returns
        -------
        list[AccumulatedResult]
            finalized arrays and their axis and unit metadata."""
        if not self.samples:
            warnings.warn(f"{self.name} has no samples; no results emitted", UserWarning, stacklevel=2)
            return []
        axes = tuple(range(-self.ndim, 0))
        value = self.xp.fft.fftshift(self.sum_k * (self.cell / (self.cells * self.samples)), axes=axes)
        if self.wigner_corrected:
            vacuum = self.strength / 2
            if self.controller.cfg.solver.k_max_um is not None:
                vacuum = vacuum * self.xp.fft.fftshift(self.controller.solver.k_mask)
            value = value - vacuum
        dims = tuple("k" + axis if axis in ("x", "y") else axis for axis in self.dims)
        lag_dims = self.dims[:-self.ndim] + (("lag_y", "lag_x") if self.ndim == 2 else ("lag_x",))
        return [AccumulatedResult("momentum_distribution", value, dims, "particles/mode",
                                  "Momentum distribution", self.wigner_corrected, True),
                AccumulatedResult("g1", g1(value, ndim=self.ndim), lag_dims, "",
                                  "First-order spatial correlation", self.wigner_corrected)]


@register_accumulator("g2")
class G2Accumulator(Accumulator):
    """Accumulate normally ordered density moments and their ratio.

    Attributes
    ----------
    sum_density : array
        Sum of |ψ|² samples in µm^-ndim.
    sum_density_squared : array
        Sum of |ψ|⁴ samples in µm^(-2 ndim)."""
    name = "g2"

    def __init__(self, controller, **params):
        """Initialize public state and configure result processing.

        Parameters
        ----------
        controller : SimulationController
            simulation and grid configuration, state, and model.
        params : mapping
            additional accumulator options, rejected by the base class."""
        super().__init__(controller, **params)
        self.sum_density = self.xp.zeros(self.shape, dtype=self.xp.float64)
        self.sum_density_squared = self.xp.zeros(self.shape, dtype=self.xp.float64)

    def update(self, state, t) -> None:
        """Add a scheduled field sample.

        Parameters
        ----------
        state : SimulationState
            device field state at the sample time.
        t : float
            simulation time in ps."""
        real = state.psi.real.astype(self.xp.float64, copy=False)
        imag = state.psi.imag.astype(self.xp.float64, copy=False)
        density = real * real + imag * imag
        self.sum_density += density
        self.sum_density_squared += density * density
        self._sampled(t)

    def state_dict(self):
        """Capture sample counts and raw device sums for checkpointing.

        Returns
        -------
        dict
            sample metadata and device sums for checkpointing."""
        return {**super().state_dict(), "sum_density": self.sum_density,
                "sum_density_squared": self.sum_density_squared}

    def load_state_dict(self, values):
        """Restore sample metadata and accumulated backend arrays.

        Parameters
        ----------
        values : mapping
            saved sample counts, times, and backend arrays."""
        super().load_state_dict(values)
        self.sum_density = self.xp.asarray(values["sum_density"], dtype=self.xp.float64)
        self.sum_density_squared = self.xp.asarray(values["sum_density_squared"], dtype=self.xp.float64)

    def results(self):
        """Finalize accumulated estimates with their normalization and units.

        Returns
        -------
        list[AccumulatedResult]
            finalized arrays and their axis and unit metadata."""
        if not self.samples:
            warnings.warn(f"{self.name} has no samples; no results emitted", UserWarning, stacklevel=2)
            return []
        mean = self.sum_density / self.samples
        squared = self.sum_density_squared / self.samples
        if self.wigner_corrected:
            squared = squared - 2 * self.delta * mean + self.delta * self.delta / 2
            mean = mean - self.delta / 2
        units = f"µm^-{self.ndim}"
        return [AccumulatedResult("density_mean", mean, self.dims, units,
                                  "Mean density", self.wigner_corrected, True),
                AccumulatedResult("density_squared_mean", squared, self.dims, f"µm^-{2 * self.ndim}",
                                  "Mean squared density", self.wigner_corrected, True),
                AccumulatedResult("g2", g2(mean, squared), self.dims, "",
                                  "Second-order correlation", self.wigner_corrected)]


class Spectrum(Accumulator):
    """Accumulate a time-resolved field cut using overlapping Hann windows.

    Attributes
    ----------
    segment : int
        Number of time samples per Hann-window FFT segment.
    y : float
        Scalar cut position in µm for two-dimensional spectrum-x.
    position : int
        Next circular-buffer write index.
    since_segment : int
        Samples collected since the latest completed segment.
    segments : int
        Number of completed overlapping FFT segments.
    row : int or None
        Grid row nearest the requested y-cut, when applicable.
    ring : array
        Circular complex field history with time as the first axis.
    psd_sum : array
        Sum of windowed temporal FFT power with the energy axis before x or kx.
    window : array
        Broadcast periodic Hann weights along the segment time axis.
    window_power : float
        Sum of squared Hann weights over one segment."""
    parameter_keys = frozenset({"segment", "y"})
    axis = ""

    def __init__(self, controller, *, segment=1024, y=0.0, **params):
        """Initialize public state and configure result processing.

        Parameters
        ----------
        controller : SimulationController
            simulation and grid configuration, state, and model.
        segment : int
            samples per Hann-window FFT segment; default 1024.
        y : float
            Scalar y-cut position in µm for two-dimensional spectrum-x.
        params : mapping
            additional accumulator options, rejected by the base class."""
        super().__init__(controller, **params)
        self.segment = segment
        self.y = y
        self.position = 0
        self.since_segment = 0
        self.segments = 0
        self.row = None
        if self.ndim == 2 and self.axis == "x":
            self.row = int(self.xp.argmin(self.xp.abs(controller.grid.Y[:, 0] - y)))
        cut_shape = (*self.shape[:-2], self.shape[-1]) if self.ndim == 2 else self.shape
        self.ring = self.xp.zeros((segment, *cut_shape), dtype=controller.state.field.dtype)
        self.psd_sum = self.xp.zeros((*cut_shape[:-1], segment, cut_shape[-1]), dtype=self.xp.float64)
        indices = self.xp.arange(segment, dtype=self.xp.float64)
        self.window = 0.5 - 0.5 * self.xp.cos(2 * self.xp.pi * indices / segment)
        self.window_power = self.xp.sum(self.window * self.window)
        self.window = self.window.reshape((segment,) + (1,) * len(cut_shape))

    def update(self, state, t) -> None:
        """Add a scheduled field sample.

        Parameters
        ----------
        state : SimulationState
            device field state at the sample time.
        t : float
            simulation time in ps."""
        if self.axis == "k":
            line = state.field.sum(axis=-2) if self.ndim == 2 else state.field
            line = self.xp.fft.fft(line, axis=-1)
            line = line * (self.cell / self.cells) ** 0.5
            line = line if state.batched else line[0]
            if state.components == 1:
                line = line[:, 0] if state.batched else line[0]
            line = self.xp.fft.fftshift(line, axes=-1)
        else:
            line = state.psi[..., self.row, :] if self.ndim == 2 else state.psi
        self.ring[self.position] = line
        self.position = (self.position + 1) % self.segment
        self.since_segment += 1
        self._sampled(t)
        if self.samples >= self.segment and (self.segments == 0 or self.since_segment >= self.segment // 2):
            block = self.xp.concatenate((self.ring[self.position:], self.ring[:self.position]), axis=0)
            transformed = self.xp.fft.fft(block * self.window, axis=0)
            real = transformed.real.astype(self.xp.float64, copy=False)
            imag = transformed.imag.astype(self.xp.float64, copy=False)
            power = self.xp.moveaxis(real * real + imag * imag, 0, -2)
            self.psd_sum += power
            self.segments += 1
            self.since_segment = 0

    def state_dict(self):
        """Capture sample counts and raw device sums for checkpointing.

        Returns
        -------
        dict
            sample metadata and device sums for checkpointing."""
        return {**super().state_dict(), "psd_sum": self.psd_sum, "ring": self.ring,
                "position": self.xp.asarray([self.position]),
                "since_segment": self.xp.asarray([self.since_segment]),
                "segments": self.xp.asarray([self.segments])}

    def load_state_dict(self, values):
        """Restore sample metadata and accumulated backend arrays.

        Parameters
        ----------
        values : mapping
            saved sample counts, times, and backend arrays."""
        super().load_state_dict(values)
        self.psd_sum = self.xp.asarray(values["psd_sum"], dtype=self.xp.float64)
        self.ring = self.xp.asarray(values["ring"], dtype=self.ring.dtype)
        self.position = int(values["position"][0])
        self.since_segment = int(values["since_segment"][0])
        self.segments = int(values["segments"][0])

    def results(self):
        """Finalize accumulated estimates with their normalization and units.

        Returns
        -------
        list[AccumulatedResult]
            finalized arrays and their axis and unit metadata."""
        if not self.segments:
            warnings.warn(f"{self.name} has no completed segments; no spectrum emitted", UserWarning, stacklevel=2)
            return []
        members = self.controller._member_configs or [self.controller.cfg]
        hbar = self.xp.asarray([member.physics.hbar for member in members], dtype=self.xp.float64)
        spacing = self.every or self.controller.cfg.result.save_every or self.controller.cfg.solver.dt
        frequencies = self.xp.fft.fftfreq(self.segment, d=spacing)
        order = self.xp.argsort(-frequencies)
        delta_energy = 2 * self.xp.pi * hbar / (self.segment * spacing)
        shifts = [member.drive.energy if member.drive.enabled else 0.0 for member in members]
        if self.controller.state.batched:
            energy = -2 * self.xp.pi * hbar[:, None] * frequencies[order][None, :]
            energy = energy + self.xp.asarray(shifts)[:, None]
            delta_energy = delta_energy.reshape((len(members),) + (1,) * (self.psd_sum.ndim - 1))
        else:
            energy = -2 * self.xp.pi * hbar[0] * frequencies[order] + shifts[0]
            delta_energy = delta_energy[0]
        value = self.xp.take(self.psd_sum, order, axis=-2)
        value = value / (self.segments * self.segment * self.window_power * delta_energy)
        prefix = (("member",) if self.controller.state.batched else ()) + (("component",) if self.controller.state.components == 2 else ())
        name = f"spectrum_{self.axis}"
        units = "particles/mode/meV" if self.axis == "k" else f"µm^-{self.ndim} meV^-1"
        return [AccumulatedResult(name, value, (*prefix, "E", "kx" if self.axis == "k" else "x"),
                                  units, f"Spectrum {self.axis}", False, True),
                AccumulatedResult(f"{name}_energy", energy,
                                  (("member",) if self.controller.state.batched else ()) + ("E",),
                                  "meV", "Energy")]


@register_accumulator("spectrum-k")
class SpectrumK(Spectrum):
    """Momentum cut at ky = 0."""
    name = "spectrum-k"
    axis = "k"
    parameter_keys = frozenset({"segment"})


@register_accumulator("spectrum-x")
class SpectrumX(Spectrum):
    """Real-space cut at the row nearest y."""
    name = "spectrum-x"
    axis = "x"
