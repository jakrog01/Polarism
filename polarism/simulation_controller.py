"""High-level simulation setup and execution."""
from __future__ import annotations

from typing import TYPE_CHECKING, Union
from copy import copy
from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import signal
import tempfile
import threading

import h5py
import numpy as np

from tqdm import tqdm

from polarism.boundary_conditions.boundary_condition import BoundaryCondition
from polarism.compute_engine import compute_engine, has_full_rate_fp64
from polarism.config.dtype_utils import complex_dtype, real_dtype
from polarism.config.validation import _validate_time_multiple, validate_config
from polarism.dispersion import available_dispersions
from polarism.envelopes import create_envelope
from polarism.grid.create_grid import create_grid
from polarism.grid.simulation_grid import SimulationGrid
from polarism.laser.laser_factory import LaserFactory
from polarism.laser.pump_field import BatchedPumpField, PumpField
from polarism.model import CoherentDrive, Model
from polarism.model_terms import available_terms
from polarism.config.batch_physics import BatchPhysics
from polarism.noise import NoiseApplier
from polarism.noise.extra import ExtraVacuumNoise
from polarism.noise.stochastic import draw_seed
from polarism.plugins import load_plugins
from polarism.potential.create_potential import create_potential
from polarism.profiles import create_profile
from polarism.reservoir.abstract_reservoir import AbstractReservoir
from polarism.reservoir.create_reservoir import create_reservoir
from polarism.results.real_time_visualization import RealTimeVisualization
from polarism.results.result_groups import Results2D, ResultScalar, ResultScalarGroup
from polarism.results.result_node import ResultNode
from polarism.results.observable_registry import available_observables
from polarism.results.accumulators import AccumulatedResult, available_accumulators
from polarism.results.storage import StorageContext
from polarism.results.results_manager import ResultsManager
from polarism.results.visitors.result_visitor import ResultVisitor
from polarism.results.visitors.animation_visitor import AnimationFieldSpec, AnimationVisitor
from polarism.results.visitors.storage_visitor import StorageVisitor, create_run_directory
from polarism.results.visitors.visualization_visitor import VisualizationVisitor
from polarism.simulation_state import SimulationState
from polarism.solver.abstract_solver import AbstractSolver
from polarism.solver.create_solver import create_solver
from polarism.solver.solver_compatibility import check_solver_compatibility

if TYPE_CHECKING:
    import cupy as cp

    from polarism.config.simulation_parameters import Config


def _compute_density(**ctx):
    """Compute the condensate density."""
    xp = compute_engine.xp
    return xp.abs(ctx["state"].psi) ** 2


def _compute_stokes(**ctx):
    """Return S0, S1, S2, S3 in the circular basis."""
    xp = compute_engine.xp
    state = ctx["state"]
    plus = state.psi_plus
    minus = state.psi_minus
    coherence = xp.conj(plus) * minus
    axis = 1 if state.batched else 0
    return xp.stack((xp.abs(plus) ** 2 + xp.abs(minus) ** 2,
                     2 * coherence.real, 2 * coherence.imag,
                     xp.abs(plus) ** 2 - xp.abs(minus) ** 2), axis=axis)


def _compute_degree_of_polarization(**ctx):
    """Return the local Stokes-vector length divided by S0."""
    xp = compute_engine.xp
    stokes = _compute_stokes(**ctx)
    axis = 1 if ctx["state"].batched else 0
    s0 = xp.take(stokes, 0, axis=axis)
    polarized = xp.sqrt((xp.take(stokes, xp.asarray([1, 2, 3]), axis=axis) ** 2).sum(axis=axis))
    return xp.where(s0 > 0, polarized / xp.maximum(s0, 1e-30), 0)


def _compute_total_norm(**ctx):
    """Compute the total condensate norm."""
    xp = compute_engine.xp
    grid = ctx["grid"]
    psi = ctx["state"].psi
    total = ((xp.abs(psi) ** 2).sum(axis=tuple(range(-grid.ndim, 0)))
             if ctx["state"].batched else (xp.abs(psi) ** 2).sum())
    if ctx["state"].components == 2 and ctx["state"].batched:
        total = total.sum(axis=1)
    for spacing in reversed(grid.spacing):
        total = total * spacing
    return total


def _compute_psi(**ctx):
    """Return the current condensate field."""
    return ctx["state"].psi


def _compute_pump_field(**ctx):
    """Return the full pump field."""
    return ctx["P_total"]


def _json_value(value):
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def _config_signature(config):
    data = _json_value(config)
    for name in ("result", "checkpoint", "stop", "compute_engine", "sweep"):
        data.pop(name, None)
    data["solver"].pop("total_time", None)
    if data["solver"].get("k_max_um") is None:
        data["solver"].pop("k_max_um", None)
    return data


def _differing_paths(saved, current, prefix=""):
    if isinstance(saved, dict) and isinstance(current, dict):
        keys = sorted(saved.keys() | current.keys())
        return [path for key in keys
                for path in ([f"{prefix}.{key}" if prefix else key]
                             if key not in saved or key not in current else
                             _differing_paths(saved[key], current[key],
                                              f"{prefix}.{key}" if prefix else key))]
    if isinstance(saved, list) and isinstance(current, list):
        if len(saved) != len(current):
            return [prefix]
        return [path for index, (left, right) in enumerate(zip(saved, current))
                for path in _differing_paths(left, right, f"{prefix}[{index}]")]
    return [] if saved == current else [prefix]


_fp64_notice_shown = False


@dataclass(frozen=True)
class RunEventView:
    """Provide an immutable snapshot to an event predicate.

    Attributes
    ----------
    t : float
        Snapshot time in ps.
    step : int
        Completed solver step count.
    psi : numpy.ndarray
        Read-only complex field in sqrt(1/um^2), with public state shape.
    density : numpy.ndarray
        Read-only |psi|^2 in 1/um^2, same shape as psi.
    reservoir : tuple[numpy.ndarray, ...]
        Read-only reservoir densities in 1/um^2, each with public axes.
    batched : bool
        Whether arrays include a leading batch axis.
    batch_size : int
        Number of sweep members.
    """
    t: float
    step: int
    psi: np.ndarray
    density: np.ndarray
    reservoir: tuple[np.ndarray, ...]
    batched: bool
    batch_size: int


def _model_component(name: str) -> property:
    """Expose a model component on the controller, kept in sync with the model."""
    def get(self):
        model = self.__dict__.get("model")
        return getattr(model, name) if model is not None else self.__dict__[f"_{name}"]

    def set(self, value):
        model = self.__dict__.get("model")
        if model is not None:
            setattr(model, name, value)
        self.__dict__[f"_{name}"] = value

    return property(get, set)


class SimulationController:
    """Own a configured simulation and its output lifecycle.

    Attributes
    ----------
    cfg : Config
        Validated simulation settings.
    grid : SimulationGrid
        Spatial mesh, coordinates in um.
    boundary_condition : BoundaryCondition
        Solver boundary action and absorbing potential.
    potential : ndarray
        External and absorbing energy potential in meV, with grid axes.
    pump_field : PumpField
        Time-dependent reservoir injection in density per ps.
    lasers : list
        Configured incoherent pump sources.
    reservoir : AbstractReservoir
        Mutable reservoir densities in 1/um^2.
    state : SimulationState
        Condensate field and clock.
    solver : AbstractSolver
        Time integrator.
    visualizer : RealTimeVisualization or None
        Optional live field display.
    next_viz_time : float
        Next live display update time in ps.
    results_manager : ResultsManager
        Observable and result visitor coordinator.
    storage_visitor : StorageVisitor or None
        Optional persistent result writer.
    animation_visitor : AnimationVisitor or None
        Optional animation recorder.
    """
    cfg: Config
    grid: SimulationGrid
    boundary_condition: BoundaryCondition = _model_component("boundary")
    potential: Union["np.ndarray", "cp.ndarray"] = _model_component("potential")
    pump_field = _model_component("pump")
    lasers: list
    reservoir: AbstractReservoir = _model_component("reservoir")
    state: SimulationState
    solver: AbstractSolver
    visualizer: RealTimeVisualization | None
    next_viz_time: float
    results_manager: ResultsManager
    storage_visitor: StorageVisitor | None
    animation_visitor: AnimationVisitor | None

    def __init__(self, cfg: Config, members: list[dict] | None = None,
                 output_dir: str | Path | None = None, member_indices: list[int] | None = None):
        """Assemble the configured mesh, model, solver, and result pipeline.

        Parameters
        ----------
        cfg : Config
            Simulation setup; lengths in um, times in ps, energies in meV.
        members : list[dict] or None, default None
            Nonempty per-member override mappings for a parameter sweep.
        output_dir : str or pathlib.Path or None, default None
            Optional output directory override.
        member_indices : list[int] or None, default None
            Original sweep indices corresponding to members.

        Raises
        ------
        ValueError
            If members is empty or result.view_member is outside the batch;
            configuration and solver compatibility validation errors propagate.
        """
        from polarism.sweep_config import apply_overrides
        if members is not None and len(members) == 0:
            raise ValueError("members must contain at least one override mapping")
        cfg = copy(cfg)
        cfg.noise = replace(cfg.noise)
        indices = member_indices or list(range(len(members or [cfg])))
        self._seed_drawn = cfg.noise.seed is None and cfg.checkpoint.resume_from is None
        if cfg.noise.seed is None:
            if cfg.checkpoint.resume_from is not None:
                with h5py.File(cfg.checkpoint.resume_from, "r") as saved:
                    version = saved.attrs.get("checkpoint_version")
                    if version != 2:
                        raise ValueError(f"checkpoint format v{version} is not supported by this Polarism version; supported: 2")
                    if "config_json" not in saved.attrs:
                        raise ValueError("checkpoint is missing config_json")
                    cfg.noise.seed = int(json.loads(saved.attrs["config_json"])["noise"]["seed"])
            else:
                cfg.noise.seed = draw_seed()
        member_configs = ([apply_overrides(cfg, overrides) for overrides in members]
                          if members is not None else None)
        for member in member_configs or []:
            if member.noise.seed is None:
                member.noise.seed = cfg.noise.seed
        if member_configs is not None and len(member_configs) == 1:
            cfg = member_configs[0]
        batched = member_configs is not None and len(member_configs) >= 2
        self.cfg = cfg
        self._batched = batched
        self._member_configs = member_configs
        self._member_overrides = _json_value(members) if members is not None else None
        self._output_dir = Path(output_dir) if output_dir is not None else None
        self._member_indices = indices
        if member_configs is not None and cfg.result.view_member >= len(member_configs):
            raise ValueError("result.view_member is outside the batch")
        compute_engine.configure(cfg.compute_engine)
        self.xp = compute_engine.xp

        global _fp64_notice_shown
        if (compute_engine.use_gpu and cfg.solver.precision == "double"
                and not _fp64_notice_shown):
            properties = self.xp.cuda.runtime.getDeviceProperties(
                self.xp.cuda.runtime.getDevice()
            )
            if not has_full_rate_fp64(properties["major"], properties["minor"]):
                import sys
                name = properties["name"]
                if isinstance(name, bytes):
                    name = name.decode()
                print(
                    f"{name}: double precision runs at a fraction of single "
                    "precision speed on this GPU class; "
                    'solver.precision="single" is typically several times faster.',
                    file=sys.stderr,
                )
                _fp64_notice_shown = True

        load_plugins()
        validate_config(cfg)
        check_solver_compatibility(cfg)

        self.grid = create_grid(cfg.grid)
        self._profile_y = self.xp.zeros_like(self.grid.X) if self.grid.ndim == 1 else self.grid.Y
        batch_physics = None
        shared_physics = member_configs[0].physics if batched else cfg.physics
        if batched:
            from polarism.config.batch_physics import _FLOAT_FIELDS
            batch_physics = {
                name: np.asarray([getattr(member.physics, name) for member in member_configs])
                for name in _FLOAT_FIELDS
                if any(getattr(member.physics, name) != getattr(member_configs[0].physics, name)
                       for member in member_configs[1:])
            }
        self.boundary_condition = BoundaryCondition(
            self.grid, cfg.boundary_condition, shared_physics, cfg.solver.dt,
            batch_physics=batch_physics,
        )
        if batched:
            potentials = [create_potential(member.potential, self.grid)
                          for member in member_configs]
            self.potential = (potentials[0] if all(bool(self.xp.array_equal(potentials[0], item))
                              for item in potentials[1:]) else self.xp.stack(potentials)[:, None])
            member_lasers = [LaserFactory.create_laser(
                member.laser, self.grid.X, self._profile_y, cfg.solver.precision,
                self.grid) for member in member_configs]
            self.lasers = member_lasers[0]
            self.pump_field = BatchedPumpField(member_lasers, self.grid, cfg.solver.precision)
            self.reservoir = create_reservoir(cfg.reservoir, shared_physics, self.grid,
                                              cfg.solver.precision, batch_size=len(member_configs),
                                              batch_physics=batch_physics)
            states = [SimulationState(
                self.grid, member.noise.initial_amplitude if member.noise.enabled else 0.0,
                cfg.solver.precision,
                mode=member.noise.initial if member.noise.enabled else "none",
                k_cutoff_um=member.noise.initial_k_cutoff_um,
                seed=member.noise.seed,
                initial_condition=member.initial_condition,
                components=2 if member.physics.spin == "spinor" else 1,
            ) for member in member_configs]
            initial_fields = self.xp.stack([state.psi for state in states])
            self.state = states[0]
            self.state.batch_size = len(states)
            self.state.batched = True
            self.state.psi = initial_fields
        else:
            self.potential = create_potential(cfg.potential, self.grid)
            self.lasers = LaserFactory.create_laser(cfg.laser, self.grid.X, self._profile_y, cfg.solver.precision,
                                                    self.grid)
            self.pump_field = PumpField(self.lasers, self.grid, cfg.solver.precision)
            self.reservoir = create_reservoir(cfg.reservoir, cfg.physics, self.grid, cfg.solver.precision)
            self.state = SimulationState(
                self.grid,
                cfg.noise.initial_amplitude if cfg.noise.enabled else 0.0,
                cfg.solver.precision,
                mode=cfg.noise.initial if cfg.noise.enabled else "none",
                k_cutoff_um=cfg.noise.initial_k_cutoff_um,
                seed=cfg.noise.seed,
                initial_condition=cfg.initial_condition,
                components=2 if cfg.physics.spin == "spinor" else 1,
            )
        self._batch_physics = batch_physics
        self.max_laser_power = self._compute_max_laser_power()

        members_for_envelope = member_configs or [cfg]
        self._potential_dynamic = any(
            member.potential.envelope.get("type") != "constant"
            for member in members_for_envelope
        )
        if self._potential_dynamic:
            self._potential_static = self.potential
        cap = self.boundary_condition.before_step_action()
        if self.xp.iscomplexobj(cap) and not self.xp.iscomplexobj(self.potential):
            self.potential = self.potential.astype(self.state.psi.dtype)
            cap = cap.astype(self.state.psi.dtype)
        self.potential = self.potential + cap

        if cfg.solver.precision == "single":
            target = (
                complex_dtype(self.xp, "single")
                if self.xp.iscomplexobj(self.potential)
                else real_dtype(self.xp, "single")
            )
            self.potential = self.potential.astype(target)
        if self._potential_dynamic:
            self._potential_static = self.xp.asarray(self._potential_static, dtype=self.potential.dtype)
            self._potential_cap = self.xp.asarray(cap, dtype=self.potential.dtype)
        self.model = self._make_model()
        self.solver = create_solver(cfg, self.grid, self.model)
        if cfg.solver.k_max_um is not None:
            self.state.project_field(self.solver.k_mask)
        self.visualizer = None
        self.next_viz_time = 0.0
        self.results_manager = ResultsManager()
        self.storage_visitor = None
        self.animation_visitor = None
        self._record_visitors: list[ResultVisitor] | None = None
        self._state_shape_explicit = batched
        self._stop_requested = False
        self._resumed = False
        self.run_directory = None
        self._events = []
        self._reset_stop_state()
        self._accumulators = {
            name: available_accumulators.lookup(name)(self, **params)
            for name, params in cfg.result.accumulators.items()
        }
        self.accumulated: dict[str, AccumulatedResult] = {}

        if cfg.checkpoint.resume_from is not None:
            self.load_checkpoint(cfg.checkpoint.resume_from)

        if cfg.result.real_time_view:
            self._init_visualizer()

        if cfg.result.save_results:
            self._init_storage()

        if self.storage_visitor is not None:
            self.run_directory = self.storage_visitor.output_dir
        elif (cfg.checkpoint.every or cfg.checkpoint.path is not None
              or cfg.checkpoint.resume_from is not None):
            self.run_directory = self._output_dir or create_run_directory(cfg.result.output_directory)
            self.run_directory.mkdir(parents=True, exist_ok=True)

        if cfg.result.animate:
            self._init_animation()

    def _compute_max_laser_power(self) -> float:
        """Return the largest configured laser power."""
        max_power = 0.0
        lasers = (self.pump_field.member_lasers[self.cfg.result.view_member]
                  if self._batched else self.lasers)
        for laser in lasers:
            if hasattr(laser, "Pmax"):
                max_power = max(max_power, laser.P0, laser.Pmax if laser.Pmax is not None else laser.P0)
            elif hasattr(laser, "P0"):
                max_power = max(max_power, laser.P0)
        return max_power if max_power > 0 else (self.cfg.laser.Pmax if self.cfg.laser.Pmax is not None else self.cfg.laser.P0)

    def _init_visualizer(self) -> None:
        """Set up live result plotting."""
        extent = [
            self.grid.X.min(),
            self.grid.X.max(),
            self.grid.Y.min(),
            self.grid.Y.max(),
        ]

        nodes = self._build_result_nodes()

        fields_2d = []
        scalars = []
        for node in nodes:
            if not node.expose:
                continue
            if node.cmap is not None:
                fields_2d.append(Results2D(node.name, cmap=node.cmap, clim=node.clim, label=node.label))
            else:
                scalars.append(ResultScalar(node.name, label=node.label))

        scalar_groups = []
        if self.cfg.laser.expose_results:
            scalar_groups.append(
                ResultScalarGroup(
                    "P_lasers", [f"L{i}" for i in range(len(self.lasers))]
                )
            )

        self.visualizer = RealTimeVisualization(
            fields_2d=fields_2d,
            scalars=scalars,
            scalar_groups=scalar_groups,
            tmax=self.cfg.solver.total_time,
            grid_extent=extent,
        )

        self.results_manager.nodes = nodes
        self.add_visitor(VisualizationVisitor(self.visualizer, self.cfg.result.view_member if self._batched else None))

    def _init_storage(self) -> None:
        """Set up result storage."""
        if not (
            self.cfg.result.formats
            or self.cfg.result.save_hdf5
            or self.cfg.result.save_json
            or self.cfg.result.save_npy
        ):
            return

        if not self.results_manager.nodes:
            self.results_manager.nodes = self._build_result_nodes()

        context = StorageContext(
            members=len(self._member_configs) if self._member_configs is not None and (self._output_dir is not None or self._batched) else None,
            member_indices=tuple(self._member_indices) if self._member_indices is not None else None,
            member_seeds=tuple(member.noise.seed for member in self._member_configs) if self._member_configs is not None else None,
            resume=self.cfg.checkpoint.resume_from is not None,
            resume_time=self.state.t if self._resumed else None,
        )
        self.storage_visitor = StorageVisitor(
            self.cfg, x=compute_engine.to_cpu(self.grid.X if self.grid.ndim == 1 else self.grid.X[0, :]),
            y=None if self.grid.ndim == 1 else compute_engine.to_cpu(self.grid.Y[:, 0]),
            output_dir=self._output_dir,
            context=context,
        )
        self.add_visitor(self.storage_visitor)

    def _init_animation(self) -> None:
        """Set up the online animation visitor from ResultParameters config."""
        if not self.results_manager.nodes:
            self.results_manager.nodes = self._build_result_nodes()

        rcfg = self.cfg.result
        wanted = set(rcfg.animation_fields) if rcfg.animation_fields else None

        panel_specs = [
            AnimationFieldSpec(
                source=node.name,
                label=node.label or node.name,
                cmap=node.cmap,
                clim=node.clim,
            )
            for node in self.results_manager.nodes
            if node.cmap is not None and (wanted is None or node.name in wanted)
        ]
        if wanted is not None:
            missing = wanted - {node.name for node in self.results_manager.nodes if node.cmap is not None}
            if missing:
                raise ValueError(f"Unknown animation panel source(s): {', '.join(sorted(missing))}")
        if not panel_specs:
            raise ValueError("animation panel selection is empty")

        if self.run_directory is None:
            self.run_directory = self._output_dir or create_run_directory(rcfg.output_directory)
            self.run_directory.mkdir(parents=True, exist_ok=True)
        out_path = Path(rcfg.animation_output or "animation.mp4")
        if not out_path.is_absolute():
            out_path = (self.run_directory / out_path).resolve()
            if not out_path.is_relative_to(self.run_directory.resolve()):
                raise ValueError("relative animation_output must stay inside the run directory")

        self.animation_visitor = AnimationVisitor(
            output_path=out_path,
            panel_specs=panel_specs,
            fps=rcfg.animation_fps,
            backend=rcfg.animation_backend,
            encoder_name=rcfg.animation_encoder,
            member=rcfg.view_member if self._batched else None,
        )
        self.add_visitor(self.animation_visitor)

    def add_visitor(self, visitor: ResultVisitor) -> None:
        """Attach a result consumer, building nodes on first use.

        Parameters
        ----------
        visitor : ResultVisitor
            Consumer of recorded fields and observables.
        """
        if not self.results_manager.nodes:
            self.results_manager.nodes = self._build_result_nodes()
        self.results_manager.add_visitor(visitor)

    def _build_result_nodes(self) -> list[ResultNode]:
        """Build the result nodes for this run."""
        nodes = [
            ResultNode(
                name="density",
                label="|ψ|²",
                units=f"µm^-{self.grid.ndim}",
                compute_fn=_compute_density,
                reduce_dim_fn=lambda f: float(f.sum()),
                cmap="magma",
                clim=None,
                expose=True,
                save=True,
                is_field=True,
            ),
            ResultNode(
                name="norm",
                label="N(t)",
                compute_fn=_compute_total_norm,
                reduce_dim_fn=lambda v: v,
                cmap=None,
                clim=None,
                expose=True,
                save=True,
                is_field=False,
            ),
        ]
        if self.state.components == 2:
            for name, component in (("density_plus", 0), ("density_minus", 1)):
                nodes.append(ResultNode(
                    name=name, label=name, units=f"µm^-{self.grid.ndim}", compute_fn=lambda component=component, **ctx:
                    self.xp.abs(ctx["state"].psi_plus if component == 0 else ctx["state"].psi_minus) ** 2,
                    reduce_dim_fn=lambda f: float(f.sum()), cmap="magma",
                    clim=None, expose=True, save=True, is_field=True,
                ))
            for name, compute in (("stokes", _compute_stokes),
                                  ("degree_of_polarization", _compute_degree_of_polarization)):
                nodes.append(ResultNode(
                    name=name, label=name,
                    units=f"µm^-{self.grid.ndim}" if name == "stokes" else None,
                    compute_fn=compute,
                    reduce_dim_fn=lambda f: f, cmap=None,
                    clim=None, expose=False, save=True, is_field=True,
                ))
        if hasattr(self.reservoir, "make_result_nodes"):
            nodes.extend(self.reservoir.make_result_nodes())
        if self._batched:
            field_nodes = {node.name: node for node in nodes if node.is_field}
            for node in nodes:
                if not node.is_field and node.name.endswith("_max"):
                    field_node = field_nodes.get(node.name[:-4])
                    if field_node is not None:
                        axes = tuple(range(-self.grid.ndim - (1 if self.state.components == 2 and getattr(self.reservoir, "components", 1) == 2 else 0), 0))
                        node.compute_fn = lambda field_node=field_node, axes=axes, **ctx: field_node.compute_fn(**ctx).max(axis=axes)
                        node.reduce_dim_fn = lambda value: value

        if self.cfg.result.save_psi:
            nodes.append(
                ResultNode(
                    name="psi", units=f"µm^-{self.grid.ndim / 2:g}", compute_fn=_compute_psi, reduce_dim_fn=lambda f: f,
                    cmap=None, clim=None, expose=False, save=True,
                    is_field=True,
                )
            )

        if self.cfg.laser.expose_results:
            nodes.append(
                ResultNode(
                    name="pump",
                    label="Pump",
                    compute_fn=_compute_pump_field,
                    reduce_dim_fn=lambda f: (
                        float(f.max()) if hasattr(f, "max") else float(f)
                    ),
                    cmap="inferno",
                    clim=(0, self.max_laser_power),
                    expose=True,
                    save=True,
                    is_field=True,
                    static=all(laser.time_independent and laser.delay <= 0
                               for lasers in (self.pump_field.member_lasers if self._batched else [self.lasers])
                               for laser in lasers),
                )
            )

        if self.model.drive is not None:
            nodes.append(
                ResultNode(
                    name="drive", label="|F(r)|",
                    compute_fn=lambda **ctx: self._drive_result_field(),
                    reduce_dim_fn=lambda f: f.max(axis=tuple(range(-self.grid.ndim, 0))) if self._batched else float(f.max()),
                    cmap="magma", clim=None, expose=True, save=True,
                    is_field=True, static=True,
                )
            )

        for name in self.cfg.result.observables:
            produced = available_observables[name](self)
            nodes.extend(produced if isinstance(produced, list) else [produced])
        return nodes

    def _drive_result_field(self):
        """Return the static drive magnitude with a batch axis when needed."""
        field = self.xp.abs(self.model.drive.spatial)
        if self.state.components == 2:
            if self._batched and field.ndim == self.grid.ndim + 1:
                return self.xp.broadcast_to(field, (len(self._member_configs), *field.shape))
            return field
        if self._batched:
            if field.ndim == self.grid.ndim:
                return self.xp.broadcast_to(field, (len(self._member_configs), *self.grid.shape))
            return field[:, 0]
        return field

    def _checkpoint_path(self) -> Path:
        """Return the configured path, creating a run directory when needed."""
        if self.cfg.checkpoint.path is not None:
            return Path(self.cfg.checkpoint.path)
        if self.run_directory is None:
            self.run_directory = self._output_dir or create_run_directory(self.cfg.result.output_directory)
            self.run_directory.mkdir(parents=True, exist_ok=True)
        return self.run_directory / "checkpoint.h5"

    def set_initial_state(self, psi, reservoir_state=None, t: float = 0.0) -> None:
        """Replace the real-space field and optional reservoir state.

        Parameters
        ----------
        psi : array_like
            Complex field in sqrt(1/um^2), with spatial axes (nx,) or
            (ny, nx), optional component axis of length 2, and optional
            leading batch axis matching the configured member count. A
            controller without members accepts only a single member.
        reservoir_state : iterable[ndarray] or None, default None
            Reservoir density fields in 1/um^2, matching model state
            shapes and order.
        t : float, default 0
            Finite nonnegative starting time in ps.

        Raises
        ------
        ValueError
            If field shape, component count, batch length, time, or
            reservoir state shape is incompatible.
        """
        dtype = complex_dtype(self.xp, self.cfg.solver.precision)
        try:
            array = self.xp.asarray(psi, dtype=dtype)
        except (TypeError, ValueError) as exc:
            raise ValueError("psi must be a rectangular numeric array") from exc
        shape = tuple(array.shape)
        spatial = self.grid.shape
        components = self.state.components
        count = len(self._member_configs) if self._member_configs is not None else 1
        if shape == spatial:
            array = self.xp.broadcast_to(array, (count, components, *spatial))
        elif shape == (components, *spatial):
            array = self.xp.broadcast_to(array, (count, components, *spatial))
        elif shape != (count, components, *spatial):
            raise ValueError(
                f"psi shape must be {spatial}, {(components, *spatial)}, or "
                f"{(count, components, *spatial)}; got {shape}"
            )
        try:
            t = float(t)
        except (TypeError, ValueError) as exc:
            raise ValueError("t must be finite and nonnegative") from exc
        if not np.isfinite(t) or t < 0:
            raise ValueError("t must be finite and nonnegative")
        batched = self._batched
        if reservoir_state is not None:
            try:
                fields = tuple(self.xp.asarray(field, dtype=real_dtype(self.xp, self.cfg.solver.precision))
                               for field in reservoir_state)
            except (TypeError, ValueError) as exc:
                raise ValueError("reservoir state must contain rectangular numeric arrays") from exc
            expected = self.reservoir.get_state()
            reservoir_components = getattr(self.reservoir, "components", 1)
            canonical = (count, reservoir_components, *spatial)
            public = ((count, *spatial) if batched else spatial) if reservoir_components == 1 else (canonical if batched else canonical[1:])
            if len(fields) != len(expected):
                raise ValueError("reservoir state field count mismatch")
            if any(field.shape not in (canonical, public) for field in fields):
                raise ValueError("reservoir batch or grid shape mismatch")
        self.state.batch_size = count
        self.state.batched = batched
        self.state.psi = array[:, 0].copy() if components == 1 and batched else (array[0, 0].copy() if components == 1 else (array.copy() if batched else array[0].copy()))
        if self.cfg.solver.k_max_um is not None:
            self.state.project_field(self.solver.k_mask)
        self.state.t0 = float(t)
        self.state.t = float(t)
        self.state.step = 0
        self._state_shape_explicit = True
        self._reset_stop_state()
        if reservoir_state is not None:
            self._restore_reservoir(fields)
        else:
            reset = getattr(self.reservoir, "reset", None)
            if callable(reset):
                if self.state.batched:
                    reset(count)
                else:
                    reset()
            else:
                zeros = tuple(self.xp.zeros(self.state.field.shape, dtype=field.dtype)
                              for field in self.reservoir.get_state())
                self.reservoir.set_state(zeros)
        self._accumulators = {
            name: available_accumulators.lookup(name)(self, **params)
            for name, params in self.cfg.result.accumulators.items()
        }
        self.accumulated = {}
        self._resumed = False
        self.next_viz_time = float(t)
        if self.cfg.solver.adaptive:
            from polarism.solver.step_controller import StepController

            self.solver.step_controller = StepController(self.solver)

    def _restore_reservoir(self, fields, *, cast: bool = True) -> None:
        """Restore saved densities without changing valid bit patterns."""
        from polarism.reservoir.double_reservoir import DoubleReservoir
        from polarism.reservoir.quadratic_double_reservoir import QuadraticDoubleReservoir
        from polarism.reservoir.single_reservoir import SingleReservoir

        dtype = real_dtype(self.xp, self.cfg.solver.precision) if cast else None
        shape = (self.state.batch_size, getattr(self.reservoir, "components", 1), *self.grid.shape)
        arrays = tuple(self.xp.asarray(field, dtype=dtype).reshape(shape).copy() for field in fields)
        if hasattr(self.reservoir, "_batched"):
            self.reservoir._batched = self.state.batched
        if type(self.reservoir) is SingleReservoir:
            self.reservoir.nR = arrays[0]
        elif type(self.reservoir) is DoubleReservoir:
            self.reservoir.nA, self.reservoir.nI = arrays
        elif type(self.reservoir) is QuadraticDoubleReservoir:
            self.reservoir.nR, self.reservoir.nI = arrays
        else:
            self.reservoir.set_state(arrays)

    def _reset_stop_state(self) -> None:
        """Clear member stop times and the previous steady-state sample."""
        self.stop_times = np.full(self.state.batch_size, np.nan, dtype=float)
        self._steady_last_step = -1
        self._steady_norm = None
        self._steady_density = None

    def add_event(self, callback, every: float) -> None:
        """Schedule a stopping predicate at fixed step intervals.

        Parameters
        ----------
        callback : callable
            Predicate receiving a read-only RunEventView.
        every : float
            Positive interval in ps, an integer multiple of solver.dt.

        Raises
        ------
        TypeError
            If callback is not callable.
        ConfigValidationError
            Propagated when every is not a positive step multiple.
        """
        if not callable(callback):
            raise TypeError("event callback must be callable")
        interval = _validate_time_multiple("event every", every, self.cfg.solver.dt)
        self._events.append((callback, interval))

    def _event_view(self) -> RunEventView:
        """Copy event inputs to read-only host arrays."""
        def snapshot(value):
            array = np.array(compute_engine.to_cpu(value), copy=True)
            array.setflags(write=False)
            return array

        psi = snapshot(self.state.psi)
        density = np.abs(psi) ** 2
        density.setflags(write=False)
        reservoir = tuple(snapshot(field if self.state.batched and getattr(self.reservoir, "components", 1) == 2 else
                                   field[:, 0] if self.state.batched else
                                   field[0] if getattr(self.reservoir, "components", 1) == 2 else field[0, 0])
                          for field in self.reservoir.get_state())
        return RunEventView(self.state.t, self.state.step, psi, density, reservoir,
                            self.state.batched, self.state.batch_size)

    def _record_stops(self, reached) -> None:
        """Record the first stop time for each selected member."""
        if reached is None or reached is False or (isinstance(reached, np.bool_) and not reached):
            return
        if reached is True or (isinstance(reached, np.bool_) and reached):
            selected = np.ones(self.state.batch_size, dtype=bool)
        else:
            selected = np.asarray(compute_engine.to_cpu(reached))
            if selected.shape != (self.state.batch_size,) or selected.dtype != np.bool_:
                raise ValueError("event must return a boolean or a boolean array of batch_size")
        self.stop_times[selected & np.isnan(self.stop_times)] = self.state.t

    def _check_steady_state(self) -> None:
        """Compare norm and density against the preceding scheduled check."""
        xp = self.xp
        density = xp.abs(self.state.psi) ** 2
        if self.state.components == 2:
            density = density.sum(axis=1 if self.state.batched else 0)
        axes = tuple(range(-self.grid.ndim, 0))
        cell = 1.0
        for spacing in self.grid.spacing:
            cell *= spacing
        norms = np.atleast_1d(compute_engine.to_cpu(density.sum(axis=axes) * cell))
        if self._steady_density is not None:
            old = self._steady_density
            old_norms = self._steady_norm
            delta = xp.sqrt(((density - old) ** 2).sum(axis=axes))
            scale = xp.sqrt((old ** 2).sum(axis=axes))
            relative_density = np.atleast_1d(compute_engine.to_cpu(delta / xp.maximum(scale, 1e-30)))
            relative_norm = np.abs(norms - old_norms) / np.maximum(old_norms, 1e-30)
            reached = (norms < 1e-30) | ((relative_norm < self.cfg.stop.rtol)
                                            & (relative_density < self.cfg.stop.rtol))
            if self.state.t >= self.cfg.stop.min_time:
                self._record_stops(reached)
        self._steady_norm = norms.copy()
        self._steady_density = density.copy()
        self._steady_last_step = self.state.step

    def save_checkpoint(self, path: str | os.PathLike) -> None:
        """Write a version-two HDF5 snapshot with atomic replacement.

        The file includes canonical condensate and reservoir fields,
        configuration, time, and adaptive/accumulator state when present.

        Parameters
        ----------
        path : str or os.PathLike
            Checkpoint destination path; parent directories are created.
        """
        from polarism import __version__

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if self.storage_visitor is not None:
            self.storage_visitor.flush()
        field = compute_engine.to_cpu(self.state.field)
        field_k = self.state.field_k
        fields = tuple(compute_engine.to_cpu(value) for value in self.reservoir.get_state())
        names = getattr(self.reservoir, "state_names", tuple(str(i) for i in range(len(fields))))
        fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
        try:
            with os.fdopen(fd, "wb"):
                pass
            with h5py.File(temporary, "w") as h5:
                h5.attrs["checkpoint_version"] = 2
                h5.attrs["polarism_version"] = __version__
                h5.attrs["step"] = self.state.step
                h5.attrs["t"] = self.state.t
                h5.attrs["t0"] = self.state.t0
                h5.attrs["dt"] = self.cfg.solver.dt
                h5.attrs["ndim"] = self.grid.ndim
                h5.attrs["shape"] = self.grid.shape
                h5.attrs["components"] = self.state.components
                h5.attrs["batched"] = self.state.batched
                h5.attrs["reservoir_type"] = self.cfg.reservoir.reservoir_type
                h5.attrs["config_json"] = json.dumps(_json_value(asdict(self.cfg)))
                h5.attrs["config_signature_json"] = json.dumps({
                    "config": _config_signature(asdict(self.cfg)),
                    "members": [_config_signature(asdict(member)) for member in self._member_configs]
                    if self._member_configs is not None else None,
                    "overrides": self._member_overrides,
                }, sort_keys=True)
                h5.attrs["member_count"] = self.state.batch_size
                if self.cfg.solver.adaptive:
                    controller = self._step_controller()
                    saved_controller = h5.create_group("step_controller")
                    saved_controller.attrs.update(controller.state_dict())
                h5.attrs["stop_time"] = self.stop_times
                h5.attrs["steady_last_step"] = self._steady_last_step
                if self._steady_norm is not None:
                    h5.attrs["steady_norm"] = self._steady_norm
                    h5.create_dataset("steady_density", data=compute_engine.to_cpu(self._steady_density))
                if self._member_configs is not None:
                    h5.attrs["member_configs_json"] = json.dumps(_json_value([
                        {name: asdict(member)[name] for name in ("physics", "laser", "potential", "drive", "noise")}
                        for member in self._member_configs
                    ]), sort_keys=True)
                h5.create_dataset("field", data=field)
                if field_k is not None:
                    h5.create_dataset("field_k", data=compute_engine.to_cpu(field_k))
                group = h5.create_group("reservoir")
                for name, value in zip(names, fields):
                    group.create_dataset(name, data=value)
                if self._accumulators:
                    accumulated = h5.create_group("accumulators")
                    for name, accumulator in self._accumulators.items():
                        saved = accumulated.create_group(name)
                        values = accumulator.state_dict()
                        saved.attrs["samples"] = values["samples"]
                        saved.attrs["t_first"] = np.nan if values["t_first"] is None else values["t_first"]
                        saved.attrs["t_last"] = np.nan if values["t_last"] is None else values["t_last"]
                        for key, value in values.items():
                            if key not in {"samples", "t_first", "t_last"}:
                                saved.create_dataset(key, data=compute_engine.to_cpu(value))
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def load_checkpoint(self, path: str | os.PathLike) -> None:
        """Restore a compatible version-two HDF5 snapshot.

        Parameters
        ----------
        path : str or os.PathLike
            Existing checkpoint path.

        Raises
        ------
        ValueError
            If format version, model settings, mesh, field shapes, or
            persisted runtime state conflict with this controller.
        """
        with h5py.File(path, "r") as h5:
            version = h5.attrs.get("checkpoint_version")
            if version != 2:
                raise ValueError(f"checkpoint format v{version} is not supported by this Polarism version; supported: 2")
            if "config_json" not in h5.attrs or "config_signature_json" not in h5.attrs:
                raise ValueError("checkpoint is missing a config signature; create a new checkpoint with this Polarism version")
            saved_config = json.loads(h5.attrs["config_json"])
            saved_signature = json.loads(h5.attrs["config_signature_json"])
            saved_members = saved_signature["members"]
            if (saved_members is None) != (self._member_configs is None):
                raise ValueError("checkpoint scalar/batched member configuration mismatch")
            if bool(h5.attrs["batched"]) != self._batched or int(h5.attrs.get("member_count", -1)) != self.state.batch_size:
                raise ValueError("checkpoint scalar/batched member count mismatch")
            if saved_members is not None and len(saved_members) != len(self._member_configs):
                raise ValueError("checkpoint member count mismatch")
            if self._seed_drawn:
                drawn = self.cfg.noise.seed
                self.cfg.noise.seed = saved_config["noise"]["seed"]
                for member, saved in zip(self._member_configs or [], saved_members or []):
                    if member.noise.seed == drawn:
                        member.noise.seed = saved["noise"]["seed"]
                self._seed_drawn = False
            current_signature = {
                "config": _config_signature(asdict(self.cfg)),
                "members": [_config_signature(asdict(member)) for member in self._member_configs]
                if self._member_configs is not None else None,
                "overrides": self._member_overrides,
            }
            differences = _differing_paths(saved_signature["config"], current_signature["config"])
            if saved_members is not None:
                differences.extend(_differing_paths(saved_members, current_signature["members"], "members"))
                differences.extend(_differing_paths(saved_signature["overrides"],
                                                 current_signature["overrides"], "member_overrides"))
            if differences:
                raise ValueError("checkpoint configuration differs: " + ", ".join(differences))
            saved_adaptive = bool(saved_config["solver"].get("adaptive", False))
            if saved_adaptive != self.cfg.solver.adaptive or ("step_controller" in h5) != self.cfg.solver.adaptive:
                raise ValueError("checkpoint adaptive mode mismatch")
            controller_state = dict(h5["step_controller"].attrs) if saved_adaptive else None
            accumulated = h5.get("accumulators")
            field = h5["field"][:]
            shape = field.shape
            if int(h5.attrs["ndim"]) != self.grid.ndim or tuple(h5.attrs["shape"]) != self.grid.shape:
                raise ValueError("checkpoint grid shape mismatch")
            if int(h5.attrs["components"]) != self.state.components or shape[1] != self.state.components:
                raise ValueError("checkpoint components mismatch")
            if shape[-self.grid.ndim:] != self.grid.shape or len(shape) != self.grid.ndim + 2:
                raise ValueError("checkpoint field shape mismatch")
            batched = bool(h5.attrs["batched"])
            public_shape = ((shape[0], *shape[1:]) if batched else shape[1:]) if self.state.components == 2 else ((shape[0], *self.grid.shape) if batched else self.grid.shape)
            if not batched and shape[0] != 1:
                raise ValueError("checkpoint batch shape mismatch")
            if self._state_shape_explicit and public_shape != self.state.psi.shape:
                raise ValueError("checkpoint batch shape mismatch")
            names = getattr(self.reservoir, "state_names", tuple(str(i) for i in range(len(self.reservoir.get_state()))))
            if set(h5["reservoir"]) != set(names):
                raise ValueError("checkpoint reservoir names mismatch")
            fields = tuple(h5["reservoir"][name][:] for name in names)
            reservoir_shape = (shape[0], getattr(self.reservoir, "components", 1), *self.grid.shape)
            if len(fields) != len(self.reservoir.get_state()) or any(x.shape != reservoir_shape for x in fields):
                raise ValueError("checkpoint reservoir batch shape mismatch")
            step = int(h5.attrs["step"])
            t = float(h5.attrs["t"])
            t0 = float(h5.attrs["t0"])
            if step < 0 or not np.isfinite(t) or not np.isfinite(t0) or t != t0 + step * self.cfg.solver.dt:
                raise ValueError("checkpoint time and step mismatch")
            field_k = h5["field_k"][:] if "field_k" in h5 else None
            if field_k is not None and field_k.shape != shape:
                raise ValueError("checkpoint spectral batch shape mismatch")
            stop_times = np.asarray(h5.attrs.get("stop_time", np.full(shape[0], np.nan)), dtype=float)
            if stop_times.shape != (shape[0],):
                raise ValueError("checkpoint stop_time shape mismatch")
            steady_last_step = int(h5.attrs.get("steady_last_step", -1))
            steady_norm = h5.attrs.get("steady_norm")
            steady_density = h5["steady_density"][:] if "steady_density" in h5 else None
            if (steady_norm is None) != (steady_density is None):
                raise ValueError("checkpoint steady-state reference is incomplete")
            steady_shape = ((shape[0], *self.grid.shape) if batched else self.grid.shape)
            if steady_norm is not None and (np.shape(steady_norm) != (shape[0],)
                                            or steady_density.shape != steady_shape):
                raise ValueError("checkpoint steady-state reference shape mismatch")
            if steady_last_step > step or steady_last_step < -1:
                raise ValueError("checkpoint steady-state check step mismatch")
            accumulator_states = {}
            for name, group in (accumulated.items() if accumulated is not None else ()):
                if name not in self._accumulators or saved_config.get("result", {}).get("accumulators", {}).get(name) != self.cfg.result.accumulators.get(name):
                    continue
                accumulator_states[name] = {
                    "samples": int(group.attrs["samples"]),
                    "t_first": None if np.isnan(group.attrs["t_first"]) else float(group.attrs["t_first"]),
                    "t_last": None if np.isnan(group.attrs["t_last"]) else float(group.attrs["t_last"]),
                    **{key: dataset[:] for key, dataset in group.items()},
                }
        self.state.batch_size = shape[0]
        self.state.batched = batched
        self.state.field = self.xp.asarray(field).copy()
        self.state.t = t
        self.state.t0 = t0
        self.state.step = step
        self._state_shape_explicit = True
        self._restore_reservoir(fields, cast=False)
        self.stop_times = stop_times.copy()
        self._steady_last_step = steady_last_step
        self._steady_norm = np.asarray(steady_norm).copy() if steady_norm is not None else None
        self._steady_density = self.xp.asarray(steady_density).copy() if steady_density is not None else None
        for name, values in accumulator_states.items():
            self._accumulators[name].load_state_dict(values)
        self._resumed = True
        if field_k is not None:
            self.state.field_k = self.xp.asarray(field_k).copy()
        self.model = self._make_model()
        self.solver = create_solver(self.cfg, self.grid, self.model)
        if self.cfg.solver.k_max_um is not None:
            self.state.project_field(self.solver.k_mask)
        if controller_state is not None:
            from polarism.solver.step_controller import StepController

            self.solver.step_controller = StepController(self.solver)
            self.solver.step_controller.load_state_dict(controller_state)

    @property
    def step_statistics(self):
        """Access accepted step sizes and trial counts for adaptive runs.

        Returns
        -------
        object or None
            StepController statistics for an adaptive solver, or None for
            fixed-step integration; time step values are in ps.
        """
        return self._step_controller().statistics if self.cfg.solver.adaptive else None

    def _step_controller(self):
        from polarism.solver.step_controller import StepController

        if not hasattr(self.solver, "step_controller"):
            self.solver.step_controller = StepController(self.solver)
        return self.solver.step_controller

    def _make_model(self) -> Model:
        """Collect solver inputs and optional stochastic noise."""
        cfg = self.cfg
        physics = BatchPhysics(
            (self._member_configs or [cfg])[0].physics,
            self._batch_physics, self.xp, cfg.solver.precision,
            ndim=self.grid.ndim,
            members=len(self._member_configs) if self._member_configs else None)
        noise = None
        if cfg.noise.enabled and cfg.noise.stochastic == "wigner" and any(
            member.noise.stochastic_strength > 0
            for member in (self._member_configs or [cfg])
        ):
            noise = NoiseApplier(
                cfg, self.grid, self._member_configs,
                absorption_rate=self.boundary_condition.absorption.density_loss_rate(),
            )
        terms = tuple(available_terms.lookup(name)(params, self.grid, physics)
                      for name, params in cfg.terms.items())
        members = self._member_configs or [cfg]
        extra_noise = None
        if noise is not None and (any(term.category == "rate" for term in terms)
                                  or any(member.physics.kinetic_relaxation_eta != 0 for member in members)):
            extra_noise = ExtraVacuumNoise(cfg, self.grid, members, terms)
        dispersion = available_dispersions.lookup(cfg.physics.dispersion)()
        drive = None
        if cfg.drive.enabled:
            spatial = []
            for member in members:
                phase = member.drive.kx * self.grid.X
                if self.grid.ndim == 2:
                    phase = phase + member.drive.ky * self.grid.Y
                source = member.drive.amplitude * create_profile(member.drive.profile, self.grid) * self.xp.exp(1j * phase)
                if self.state.components == 2:
                    polarization = self.xp.asarray([complex(value) for value in member.drive.polarization], dtype=complex_dtype(self.xp, cfg.solver.precision))
                    polarization = polarization / self.xp.sqrt((self.xp.abs(polarization) ** 2).sum())
                    source = polarization.reshape((2, *(1,) * self.grid.ndim)) * source
                spatial.append(self.xp.asarray(source, dtype=complex_dtype(self.xp, cfg.solver.precision)))
            source = (spatial[0] if len(spatial) == 1 or all(bool(self.xp.array_equal(spatial[0], item)) for item in spatial[1:])
                      else self.xp.stack(spatial)[:, None] if self.state.components == 1 else self.xp.stack(spatial))
            energies = [member.drive.energy for member in members]
            energy = (energies[0] if len(energies) == 1 or all(value == energies[0] for value in energies[1:])
                      else self.xp.asarray(energies, dtype=real_dtype(self.xp, cfg.solver.precision)).reshape((-1, 1, *(1,) * self.grid.ndim)))
            drive = CoherentDrive(source, self._member_envelope([member.drive.envelope for member in members]), energy)
        potential_envelope = None
        if self._potential_dynamic:
            potential_envelope = self._member_envelope([member.potential.envelope for member in members])
        pump_weights = None
        if self.state.components == 2:
            weights = self.xp.asarray([[(1 + member.laser.circular_polarization) / 2,
                                       (1 - member.laser.circular_polarization) / 2]
                                      for member in members], dtype=real_dtype(self.xp, cfg.solver.precision))
            pump_weights = weights.reshape((len(members), 2, *(1,) * self.grid.ndim))
        return Model(self.grid, physics, cfg.solver.precision, self.potential,
                     self.pump_field, self.reservoir, self.boundary_condition, noise,
                     terms, dispersion, drive,
                     self._potential_static if self._potential_dynamic else None,
                     self._potential_cap if self._potential_dynamic else None,
                     potential_envelope, pump_weights,
                     getattr(self.reservoir, "components", 1), extra_noise)

    def _member_envelope(self, specs):
        """Build one scalar envelope or a member-broadcast coefficient."""
        envelopes = [create_envelope(spec) for spec in specs]
        if len(envelopes) == 1 or all(spec == specs[0] for spec in specs[1:]):
            return envelopes[0]
        shape = (-1, 1, *(1,) * self.grid.ndim)
        dtype = real_dtype(self.xp, self.cfg.solver.precision)
        return lambda t: self.xp.asarray([envelope(t) for envelope in envelopes], dtype=dtype).reshape(shape)

    def run(self) -> None:
        """Advance the model through its configured duration.

        The loop records scheduled results, evaluates stop conditions,
        runs event predicates, and writes configured checkpoints.

        Raises
        ------
        ValueError
            If a restored step exceeds total_time; time-multiple
            validation errors from schedule setup propagate.
        """
        self.pump_field.lasers = self.lasers
        if self.cfg.solver.k_max_um is not None and self.state.field_k is None:
            self.state.project_field(self.solver.k_mask)
        dt = self.cfg.solver.dt
        n_steps = _validate_time_multiple("solver.total_time", self.cfg.solver.total_time, dt)
        if self.state.step > n_steps:
            raise ValueError("checkpoint step exceeds configured total_time")
        interval = (_validate_time_multiple("checkpoint.every", self.cfg.checkpoint.every, dt)
                    if self.cfg.checkpoint.every else 0)
        checkpoint_enabled = (interval > 0 or self.cfg.checkpoint.path is not None
                              or self.cfg.checkpoint.resume_from is not None)
        last_checkpoint_step = -1
        previous_handlers = {}
        self._stop_requested = False
        steady_interval = (_validate_time_multiple("stop.check_every", self.cfg.stop.check_every, dt)
                           if self.cfg.stop.steady_state else 0)
        stopping_active = bool(self._events or steady_interval or np.isfinite(self.stop_times).any())
        schedules = []
        for accumulator in self._accumulators.values():
            start = (0 if accumulator.start == 0 else
                     _validate_time_multiple("accumulator start", accumulator.start, dt))
            every = _validate_time_multiple("accumulator every",
                                            accumulator.every or self.cfg.result.save_every or dt, dt)
            stop = (n_steps if accumulator.stop is None else 0 if accumulator.stop == 0 else
                    _validate_time_multiple("accumulator stop", accumulator.stop, dt))
            schedules.append((accumulator, start, every, min(stop, n_steps)))

        def next_sample(step, start, every, stop):
            due = start if step < start else start + ((step - start) // every + 1) * every
            return due if due <= stop else None

        advance = self.solver.advance
        if schedules:
            solver_advance = advance

            def advance(model, state, count):
                target = state.step + count
                while state.step < target:
                    sample_end = target
                    for _, start, every, stop in schedules:
                        due = next_sample(state.step, start, every, stop)
                        if due is not None:
                            sample_end = min(sample_end, due)
                    solver_advance(model, state, sample_end - state.step)
                    for accumulator, start, every, stop in schedules:
                        if start <= state.step <= stop and (state.step - start) % every == 0:
                            accumulator.update(state, state.t)

        def request_stop(signum, frame):
            self._stop_requested = True

        if self.cfg.checkpoint.on_signal and threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGTERM, signal.SIGUSR1):
                previous_handlers[signum] = signal.getsignal(signum)
                signal.signal(signum, request_stop)

        try:
            if self.state.step == 0:
                for accumulator, start, _, stop in schedules:
                    if start == 0 and stop >= 0 and accumulator.samples == 0:
                        accumulator.update(self.state, self.state.t)
            if self.state.step == 0 and not self._resumed and (self.results_manager.visitors or self.storage_visitor is not None or self.animation_visitor is not None):
                self._record_results(self.state.t)
                if self.visualizer is not None:
                    self.next_viz_time += self.cfg.result.real_time_refresh_interval

            save_steps = (
                _validate_time_multiple("result.save_every", self.cfg.result.save_every, dt)
                if self.cfg.result.save_every is not None else 1
            )
            step = self.state.step
            with tqdm(total=n_steps, initial=step, desc="Simulating") as progress:
                while step < n_steps and not self._stop_requested and not (stopping_active and np.isfinite(self.stop_times).all()):
                    recording = (
                        self.storage_visitor is not None
                        or any(
                            not isinstance(visitor, VisualizationVisitor)
                            and id(visitor) not in self.results_manager._disabled_visitor_ids
                            for visitor in self.results_manager.visitors
                        )
                    )
                    if self.visualizer is not None and not self.visualizer._disabled:
                        end = step + 1
                    elif recording:
                        end = min(n_steps, ((step // save_steps) + 1) * save_steps)
                    else:
                        end = n_steps
                    if interval:
                        end = min(end, ((step // interval) + 1) * interval)
                    if previous_handlers:
                        end = min(end, step + 64)
                    if self._events:
                        for _, event_interval in self._events:
                            end = min(end, ((step // event_interval) + 1) * event_interval)
                    if steady_interval:
                        end = min(end, ((step // steady_interval) + 1) * steady_interval)
                    advance(self.model, self.state, end - step)
                    progress.update(end - step)
                    step = self.state.step
                    t_after = self.state.t
                    should_save = recording and step % save_steps == 0
                    should_viz = (
                        self.visualizer is not None and not self.visualizer._disabled
                        and t_after >= self.next_viz_time
                    )

                    if self.visualizer is not None and self.visualizer._closed:
                        print(
                            f"\nVisualization closed at t={t_after:.3f}, "
                            "stopping simulation."
                        )
                        break

                    should_animate = (
                        self.animation_visitor is not None
                        and id(self.animation_visitor) not in self.results_manager._disabled_visitor_ids
                        and step % save_steps == 0
                    )

                    if self._events:
                        view = None
                        for callback, event_interval in tuple(self._events):
                            if step % event_interval == 0:
                                if view is None:
                                    view = self._event_view()
                                self._record_stops(callback(view))
                    if steady_interval and step % steady_interval == 0 and self._steady_last_step != step:
                        self._check_steady_state()
                    stopped = stopping_active and np.isfinite(self.stop_times).all()
                    if should_save or should_viz or should_animate or (stopped and recording):
                        save_due = should_save or (stopped and recording)
                        self._record_visitors = [
                            visitor for visitor in self.results_manager.visitors
                            if (isinstance(visitor, VisualizationVisitor) and should_viz)
                            or (visitor is self.animation_visitor and should_animate)
                            or (visitor is not self.animation_visitor
                                and not isinstance(visitor, VisualizationVisitor) and save_due)
                        ]
                        try:
                            self._record_results(t_after)
                        finally:
                            self._record_visitors = None
                        if should_viz:
                            self.next_viz_time += self.cfg.result.real_time_refresh_interval
                    if interval and step % interval == 0:
                        self.save_checkpoint(self._checkpoint_path())
                        last_checkpoint_step = step
            if (checkpoint_enabled or self._stop_requested) and last_checkpoint_step != self.state.step:
                self.save_checkpoint(self._checkpoint_path())
            if stopping_active:
                indices = (self._member_indices if len(self._member_indices) == len(self.stop_times)
                           else range(len(self.stop_times)))
                values = ", ".join(
                    f"member {index}=" + ("NaN" if np.isnan(t) else f"{t:g}")
                    for index, t in zip(indices, self.stop_times)
                )
                print(f"Stop times (ps): {values}")
        finally:
            try:
                if self._accumulators:
                    finalized = [(accumulator, result)
                                 for accumulator in self._accumulators.values() if accumulator.samples
                                 for result in accumulator.results()]
                    self.accumulated = {
                        result.name: AccumulatedResult(result.name, compute_engine.to_cpu(result.value),
                                                       result.dims, result.units, result.label,
                                                       result.wigner_corrected, result.linear)
                        for _, result in finalized
                    }
                    if self.storage_visitor is not None:
                        metadata = {
                            result.name: {"samples": accumulator.samples,
                                          "t_first": accumulator.t_first,
                                          "t_last": accumulator.t_last}
                            for accumulator, result in finalized
                        }
                        self.storage_visitor.set_accumulated(self.accumulated, metadata)
                if self.storage_visitor is not None and stopping_active:
                    self.storage_visitor.set_stop_times(self.stop_times)
                if self.storage_visitor is not None and self.cfg.solver.adaptive:
                    self.storage_visitor.set_step_statistics(self.step_statistics)
                for visitor in self.results_manager.visitors:
                    finalize = getattr(visitor, "finalize", None)
                    if not callable(finalize):
                        continue
                    if visitor is self.animation_visitor:
                        try:
                            finalize()
                        except Exception as exc:
                            import sys
                            print(f"WARNING: animation finalize failed: {exc}", file=sys.stderr)
                        continue
                    finalize()
                if self.storage_visitor is not None and self.storage_visitor not in self.results_manager.visitors:
                    self.storage_visitor.finalize()
            finally:
                for signum, handler in previous_handlers.items():
                    signal.signal(signum, handler)

    def _record_results(self, t: float) -> None:
        """Evaluate the pump and send the current state to result visitors."""
        P_total = self._compute_total_pump(t)
        if self._batched and P_total.shape == (self.state.batch_size, 1, *self.grid.shape):
            P_total = P_total[:, 0]
        scalar_groups = self._get_scalar_groups()
        if self._batched:
            self.pump_field.last_components = []
        self.results_manager.step(
            t,
            visitors=self._record_visitors,
            state=self.state,
            grid=self.grid,
            P_total=P_total,
            scalar_groups=scalar_groups,
        )

    def _compute_total_pump(self, t: float) -> Union[np.ndarray, cp.ndarray]:
        """Sum laser fields at time t; callers must treat the result as read-only."""
        self.pump_field.lasers = self.lasers
        if not self._batched:
            return self.pump_field(t)
        self.pump_field.capture_components = True
        try:
            return self.pump_field(t)
        finally:
            self.pump_field.capture_components = False

    def _get_scalar_groups(self) -> dict[str, dict[str, float]]:
        """Build scalar groups from the last computed laser fields.

        Must be called after _compute_total_pump so that each laser's .P
        is already set to the current time step.
        """
        if not self.cfg.laser.expose_results:
            return {}
        if self._batched:
            terms = self.pump_field.separable_terms()
            if terms is not None:
                values = {}
                for i, field in enumerate(self.pump_field.last_components):
                    if field.ndim == self.grid.ndim:
                        values[f"L{i}"] = self.xp.broadcast_to(field.max(), (len(self._member_configs),))
                    else:
                        values[f"L{i}"] = field.max(axis=tuple(range(-self.grid.ndim, 0)))[:, 0]
                return {"P_lasers": values}
            return {"P_lasers": {
                f"L{i}": self.xp.stack([self.xp.max(lasers[i].get_power(self.grid.X, self._profile_y, self.state.t))
                                           for lasers in self.pump_field.member_lasers])
                for i in range(len(self.lasers))
            }}
        return {
            "P_lasers": {
                f"L{i}": self.xp.max(laser.P)
                for i, laser in enumerate(self.lasers)
            }
        }
