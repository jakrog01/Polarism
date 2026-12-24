"""Solver interfaces."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import wraps
from typing import ClassVar

from polarism.compute_engine import compute_engine


@dataclass(frozen=True)
class StepReport:
    """Describe whether a trial changed the state and its error estimate.

    Attributes
    ----------
    accepted : bool
        Whether the trial was accepted and its state can be retained.
    error : float or None
        Dimensionless normalized embedded error for adaptive control.
    dt_next : float or None
        Optional next proposed trial interval in ps.
    """

    accepted: bool = True
    error: float | None = None
    dt_next: float | None = None


ACCEPTED = StepReport()


_BUILTIN_RESERVOIRS = frozenset({"single", "double", "quadratic-double", "none"})


@dataclass(frozen=True)
class SolverCapabilities:
    """Features accepted by a solver implementation.

    Every field has a conservative default, so a solver declares only what
    differs. Set-valued fields accept any iterable and are stored as
    frozensets.

    Attributes
    ----------
    components : frozenset[int]
        Supported field component counts, usually 1 or 2.
    ndim : frozenset[int]
        Supported spatial dimensions, 1 or 2.
    grid_types : frozenset[str]
        Supported boundary keys such as ``'periodic'`` and
        ``'closed-interval'``.
    reservoirs : frozenset[str]
        Supported built-in reservoir type keys.
    custom_reservoirs : str
        Plugin reservoir support level, for example ``'quantitative'`` or
        ``'unsupported'``.
    potential : bool
        Whether an external potential is supported.
    kinetic_relaxation : bool
        Whether the eta-dependent Laplacian term is evaluated.
    dispersion : frozenset[str]
        Supported dispersion keys; ``'*'`` accepts any registered relation.
    terms : bool
        Whether extra model terms are supported.
    noise : frozenset[str]
        Supported noise modes, including ``'none'`` and ``'wigner'``.
    adaptive : bool
        Whether embedded adaptive stepping is implemented.
    cuda : bool
        Whether the solver offers an optimized CUDA path.
    coherent_drive : bool
        Whether the rotating-frame coherent drive is supported.
    time_dependent_potential : bool
        Whether the potential can vary in time.
    quantitative_reservoirs : frozenset[str]
        Reservoirs with quantitative coupling accuracy.
    description : str
        Human-readable explanation of numerical limitations.
    k_projection : bool
        Whether a Fourier cutoff can project the field dynamics and noise.
    """

    components: frozenset[int] = frozenset({1})
    ndim: frozenset[int] = frozenset({2})
    grid_types: frozenset[str] = frozenset({"periodic"})
    reservoirs: frozenset[str] = _BUILTIN_RESERVOIRS
    custom_reservoirs: str = "quantitative"
    potential: bool = True
    kinetic_relaxation: bool = False
    dispersion: frozenset[str] = frozenset({"parabolic"})
    terms: bool = True
    noise: frozenset[str] = frozenset({"none", "wigner"})
    adaptive: bool = False
    cuda: bool = False
    coherent_drive: bool = False
    time_dependent_potential: bool = False
    quantitative_reservoirs: frozenset[str] = _BUILTIN_RESERVOIRS
    description: str = ""
    k_projection: bool = False

    def __post_init__(self):
        for name in ("components", "ndim", "grid_types", "reservoirs",
                     "dispersion", "noise", "quantitative_reservoirs"):
            value = getattr(self, name)
            if isinstance(value, str):
                raise TypeError(f"SolverCapabilities.{name} must be a set, not str")
            object.__setattr__(self, name, frozenset(value))


DEFAULT_CAPABILITIES = SolverCapabilities(description="Plugin solver with undeclared capabilities.")


class AbstractSolver(ABC):
    """Define the interface for solver backends.

    A solver that injects the Wigner increment inside its own step, at the
    point its scheme prescribes, sets ``injects_noise = True``. The default
    ``advance`` then does not add the increment again after each step.

    Attributes
    ----------
    capabilities : SolverCapabilities
        Supported dimensions, grids, reservoirs and physics features.
    injects_noise : bool
        Whether the concrete scheme applies Wigner noise within ``step``.
    config : SimulationConfig
        Configuration used to construct the solver.
    physics : PhysicsParameters
        Scalar physics parameters from the configuration.
    batch_physics : BatchPhysics
        Batched parameters supplied by the model.
    xp : module
        NumPy or CuPy backend used for arrays.
    """

    capabilities: ClassVar[SolverCapabilities] = DEFAULT_CAPABILITIES
    injects_noise: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs):
        """Wrap subclass advances with optional one-step matched noise.

        Parameters
        ----------
        **kwargs : object
            Class creation arguments forwarded to ``ABC``.
        """
        super().__init_subclass__(**kwargs)
        original = cls.__dict__.get("advance")
        if original is not None:
            @wraps(original)
            def wrapped(self, model, state, n_steps):
                return self._advance_with_extra(original, model, state, n_steps)
            cls.advance = wrapped

    def _advance_with_extra(self, original, model, state, n_steps):
        """Apply extra noise once per completed tick of an advance.

        Parameters
        ----------
        original : callable
            Unwrapped advance implementation.
        model : Model
            Model carrying optional matched vacuum noise.
        state : SimulationState
            Mutable field and step counter.
        n_steps : int
            Number of nominal time steps.
        """
        extra = getattr(model, "extra_noise", None)
        if extra is None or getattr(self, "_extra_advance_depth", 0):
            return original(self, model, state, n_steps)
        self._extra_advance_depth = 1
        try:
            for _ in range(n_steps):
                completed = state.step
                original(self, model, state, 1)
                if state.step > completed:
                    extra.apply(model, state, completed)
        finally:
            self._extra_advance_depth = 0

    def __init__(self, config, grid, model):
        """Bind configuration and array backend shared by concrete solvers.

        Parameters
        ----------
        config : SimulationConfig
            Solver and physics configuration; time intervals are in ps.
        grid : Grid
            Spatial grid passed for the concrete solver's setup.
        model : Model
            Model containing batched physics parameters.
        """
        self.config = config
        self.physics = config.physics
        self.batch_physics = model.physics
        self.xp = compute_engine.xp

    def fixed_step_dt(self, dt=None) -> float:
        """Return the configured interval, rejecting a different requested interval."""
        configured = self.config.solver.dt
        if dt is not None and dt != configured:
            raise ValueError(f"{type(self).__name__}: configured dt={configured}, requested dt={dt}")
        return configured

    @abstractmethod
    def step(self, model, state, dt=None) -> StepReport:
        """Advance one trial using the concrete solver's numerical scheme.

        Subclasses must update the field and coupled reservoir according to
        their declared grid and reservoir capabilities. Accepted trials
        advance ``state.t``; the caller owns the fixed-step tick. Rejected
        adaptive trials must leave the physical state unchanged.

        Parameters
        ----------
        model : Model
            GPE model and reservoir supplying the right-hand side.
        state : SimulationState
            Mutable field with axes ``(batch, component, *space)`` and time in ps.
        dt : float, optional
            Fixed steps accept None or the configured interval. Adaptive
            trials require an explicit interval in ps.

        Returns
        -------
        StepReport
            Acceptance, normalized error and optional next interval in ps.

        Raises
        ------
        NotImplementedError
            If the concrete solver has not implemented stepping.
        """
        raise NotImplementedError

    def advance(self, model, state, n_steps: int) -> None:
        """Integrate a number of nominal ticks with optional adaptive trials.

        Accepted fixed steps receive one post-step Wigner increment unless
        the concrete solver injects it internally. Adaptive trials use the
        embedded-error controller and finish at the nominal target time.

        Parameters
        ----------
        model : Model
            GPE model with reservoir and optional noise applier.
        state : SimulationState
            Mutable field, reservoir context, time in ps and step counter.
        n_steps : int
            Number of configured time intervals to traverse.
        """
        return self._advance_with_extra(AbstractSolver._advance_unwrapped, model, state, n_steps)

    def _advance_unwrapped(self, model, state, n_steps: int) -> None:
        """Run the base stepping loop without extra matched noise.

        Parameters
        ----------
        model : Model
            Model supplying the right-hand side and standard noise.
        state : SimulationState
            Mutable field and clock.
        n_steps : int
            Number of nominal time steps.
        """
        self.batch_physics.check(state.field_k if state._field is None else state.field, getattr(state, "components", 1))
        if self.config.solver.adaptive:
            from polarism.solver.step_controller import StepController

            if not hasattr(self, "step_controller"):
                self.step_controller = StepController(self)
            target = state.t0 + (state.step + n_steps) * self.config.solver.dt
            while state.t < target:
                self.step_controller.trial(self, model, state, target)
            state.step += n_steps
            state.t = state.t0 + state.step * self.config.solver.dt
            return
        for _ in range(n_steps):
            completed = state.step
            report = self.step(model, state)
            if not report.accepted:
                raise RuntimeError(f"{type(self).__name__} rejected a fixed step")
            if model.noise is not None and not self.injects_noise:
                model.noise.apply_to_state(state, model.reservoir, completed)
