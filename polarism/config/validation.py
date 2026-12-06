"""Config validation and stability heuristics."""
from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING

from polarism.boundary_conditions.absorption.absorption_registry import (
    available_absorptions,
)
from polarism.dispersion import available_dispersions
from polarism.grid.create_grid import grid_boundary
from polarism.initial_condition import available_initial_conditions
from polarism.profiles import validate_profile_spec
from polarism.envelopes import create_envelope
from polarism.model_terms import available_terms
from polarism.results.builtin_observables import TWO_DIMENSIONAL_OBSERVABLES
from polarism.results.observable_registry import available_observables
from polarism.results.accumulators import available_accumulators
from polarism.results.storage import available_storages

if TYPE_CHECKING:
    from polarism.config.simulation_parameters import Config, LaserParameters

_EXPLICIT_FDM_SOLVERS = {"rk4-fdm", "rk4-fdm-fused", "rk4-cuda"}
_VALID_PRECISIONS = {"single", "double"}
_VALID_INIT_MODES = {"none", "legacy_positive_uniform", "complex_gaussian_zero_mean", "filtered_complex_gaussian"}
_VALID_PROFILE_TYPES = {"sin2", "parabolic"}
_VALID_POWER_DEFINITIONS = {"peak_amplitude", "pulse_energy"}
_RK4_NEG_REAL_AXIS_LIMIT = 2.7852935634052816


class ConfigValidationError(ValueError):
    """Raised when a required config constraint is violated."""


def _validate_time_multiple(name: str, value: float, dt: float) -> int:
    """Return the nearest positive step count for a fixed-time interval."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ConfigValidationError(f"{name} must be a positive finite time in ps")
    ratio = value / dt
    nearest = round(ratio)
    if nearest < 1 or not math.isclose(ratio, nearest, rel_tol=1e-9, abs_tol=0):
        lower = max(1, math.floor(ratio))
        upper = max(1, math.ceil(ratio))
        raise ConfigValidationError(
            f"{name} must be an integer multiple of solver.dt; nearest valid values: "
            f"{lower * dt:g} and {upper * dt:g} ps"
        )
    return nearest


def validate_config(cfg: Config) -> None:
    """Check configuration constraints and warn about explicit-step instability.

    This includes shape, option, rate, and interval constraints and an
    RK4 stability estimate for kinetic and diffusion terms.

    Parameters
    ----------
    cfg : Config
        Complete simulation configuration; times are in ps, lengths in um,
        energies in meV, and rates in 1/ps.

    Raises
    ------
    ConfigValidationError
        If a section contains an invalid value or incompatible options.
    """
    _validate_grid(cfg)
    _validate_physics(cfg)
    _validate_terms(cfg)
    _validate_noise(cfg)
    _validate_initial_condition(cfg)
    _validate_solver(cfg)
    _validate_result(cfg)
    _validate_checkpoint(cfg)
    _validate_stop(cfg)
    _validate_sweep(cfg)
    _validate_boundary(cfg)
    _validate_potential(cfg)
    _validate_drive(cfg)
    _validate_reservoir(cfg)
    _validate_laser(cfg)
    _warn_explicit_stability(cfg)


def _validate_grid(cfg: Config) -> None:
    g = cfg.grid
    if type(g.ndim) is not int or g.ndim not in (1, 2):
        raise ConfigValidationError(f"grid.ndim must be 1 or 2, got {g.ndim!r}")
    if g.nx < 1:
        raise ConfigValidationError(f"grid.nx must be >= 1, got {g.nx}")
    if g.ndim == 2 and g.ny < 1:
        raise ConfigValidationError(f"grid.ny must be >= 1, got {g.ny}")
    if g.lx <= 0.0:
        raise ConfigValidationError(f"grid.lx must be > 0, got {g.lx}")
    if g.ndim == 2 and g.ly <= 0.0:
        raise ConfigValidationError(f"grid.ly must be > 0, got {g.ly}")


def _validate_physics(cfg: Config) -> None:
    p = cfg.physics
    if not isinstance(p.spin, str) or p.spin not in {"scalar", "spinor"}:
        raise ConfigValidationError("physics.spin must be 'scalar' or 'spinor'")
    for name in ("alpha_2", "zeeman", "te_tm"):
        value = getattr(p, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ConfigValidationError(f"physics.{name} must be a finite number")
        if p.spin == "scalar" and value != 0:
            warnings.warn(f"physics.{name} is ignored for scalar runs", UserWarning, stacklevel=2)
    if p.hbar <= 0.0:
        raise ConfigValidationError(f"physics.hbar must be > 0, got {p.hbar}")
    if p.m_eff <= 0.0:
        raise ConfigValidationError(f"physics.m_eff must be > 0, got {p.m_eff}")

    for name in ("gamma_C", "gamma_R", "gamma_I", "gamma_A", "R", "R_IA", "R_AI", "kappa"):
        val = getattr(p, name, None)
        if val is not None and val < 0.0:
            raise ConfigValidationError(
                f"physics.{name} must be >= 0 (decay/scattering/transfer rates cannot be negative), "
                f"got {val}"
            )

    for name in ("g_C", "g_R", "g_I", "kinetic_relaxation_eta", "reservoir_diffusion_I", "reservoir_diffusion_A", "reservoir_diffusion_R"):
        val = getattr(p, name, None)
        if val is not None and val < 0.0:
            raise ConfigValidationError(
                f"physics.{name} must be >= 0 (interaction/relaxation/diffusion coefficients cannot be negative), "
                f"got {val}"
            )

    try:
        available_dispersions.lookup(p.dispersion)
    except ValueError as exc:
        raise ConfigValidationError(f"physics.dispersion: {exc}") from exc


def _validate_terms(cfg: Config) -> None:
    if not isinstance(cfg.terms, dict):
        raise ConfigValidationError("terms must map term names to parameter mappings")
    for name, params in cfg.terms.items():
        try:
            available_terms.lookup(name)
        except ValueError as exc:
            raise ConfigValidationError(f"terms: {exc}") from exc
        if not isinstance(params, dict):
            raise ConfigValidationError(f"terms.{name} must be a mapping of parameters")


def _validate_noise(cfg: Config) -> None:
    n = cfg.noise
    if type(n.enabled) is not bool:
        raise ConfigValidationError(f"noise.enabled must be a boolean, got {n.enabled!r}")
    if n.seed is not None and (type(n.seed) is not int or n.seed < 0 or n.seed > (1 << 63) - 1):
        raise ConfigValidationError(f"noise.seed must be a non-negative int64 or null, got {n.seed!r}")
    if not isinstance(n.initial_amplitude, (int, float)) or not math.isfinite(n.initial_amplitude) or n.initial_amplitude < 0:
        raise ConfigValidationError(
            f"noise.initial_amplitude must be finite and >= 0, got {n.initial_amplitude!r}"
        )
    if n.initial not in _VALID_INIT_MODES:
        raise ConfigValidationError(
            f"noise.initial='{n.initial}' is not recognised. "
            f"Valid values: {sorted(_VALID_INIT_MODES)}."
        )
    if n.initial == "filtered_complex_gaussian":
        k_cut = n.initial_k_cutoff_um
        if not isinstance(k_cut, (int, float)) or not math.isfinite(k_cut) or k_cut <= 0.0:
            raise ConfigValidationError(
                f"noise.initial_k_cutoff_um must be > 0 when "
                f"noise.initial='filtered_complex_gaussian', got {k_cut!r}."
            )
    if n.stochastic not in {"none", "wigner"}:
        raise ConfigValidationError(f"noise.stochastic must be 'none' or 'wigner', got {n.stochastic!r}")
    if not isinstance(n.stochastic_strength, (int, float)) or not math.isfinite(n.stochastic_strength) or n.stochastic_strength < 0:
        raise ConfigValidationError(f"noise.stochastic_strength must be finite and >= 0, got {n.stochastic_strength!r}")


def _validate_initial_condition(cfg: Config) -> None:
    ic = cfg.initial_condition
    if not isinstance(ic.type, str):
        raise ConfigValidationError(f"initial_condition.type must be a string, got {ic.type!r}")
    try:
        available_initial_conditions.lookup(ic.type)
    except ValueError as exc:
        raise ConfigValidationError(f"initial_condition.type: {exc}") from exc
    for name in ("amplitude", "x0", "y0", "kx", "ky", "core_width"):
        value = getattr(ic, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ConfigValidationError(f"initial_condition.{name} must be a finite number, got {value!r}")
    if ic.amplitude < 0:
        raise ConfigValidationError(f"initial_condition.amplitude must be >= 0, got {ic.amplitude!r}")
    if ic.core_width <= 0:
        raise ConfigValidationError(f"initial_condition.core_width must be > 0, got {ic.core_width!r}")
    for name in ("charge", "frame"):
        if type(getattr(ic, name)) is not int:
            raise ConfigValidationError(f"initial_condition.{name} must be an integer, got {getattr(ic, name)!r}")
    if ic.path is not None and (not isinstance(ic.path, str) or not ic.path):
        raise ConfigValidationError("initial_condition.path must be a nonempty path or None")
    if not isinstance(ic.extra, dict):
        raise ConfigValidationError("initial_condition.extra must be a mapping")
    if ic.type == "file" and ic.path is None:
        raise ConfigValidationError("initial_condition.path is required when initial_condition.type='file'")
    if ic.type == "vortex" and cfg.grid.ndim != 2:
        raise ConfigValidationError("initial_condition.type='vortex' requires a 2D grid")


def _validate_solver(cfg: Config) -> None:
    s = cfg.solver
    from polarism.solver.solver_compatibility import solver_capabilities
    components = 2 if cfg.physics.spin == "spinor" else 1
    if components not in solver_capabilities(s.method).components:
        raise ConfigValidationError(f"solver.method={s.method!r} does not support {components} components")
    if cfg.grid.ndim not in solver_capabilities(s.method).ndim:
        raise ConfigValidationError(f"solver.method={s.method!r} does not support grid.ndim={cfg.grid.ndim}")
    if cfg.grid.ndim == 1 and s.laplacian == "isotropic-9pt":
        raise ConfigValidationError("solver.laplacian='isotropic-9pt' is not supported in 1D")
    if (cfg.physics.spin == "spinor" and s.method == "rk4-cuda"
            and s.laplacian == "isotropic-9pt" and not cfg.compute_engine.use_gpu):
        raise ConfigValidationError(
            "solver.laplacian='isotropic-9pt' requires compute_engine.use_gpu=True for spinor rk4-cuda")
    if s.tableau not in {"rk4", "dp5", "dop853", "vern7", "vern9"}:
        raise ConfigValidationError(
            "solver.tableau must be one of rk4, dp5, dop853, vern7, vern9"
        )
    if s.dt <= 0.0:
        raise ConfigValidationError(f"solver.dt must be > 0, got {s.dt}")
    if s.total_time <= 0.0:
        raise ConfigValidationError(f"solver.total_time must be > 0, got {s.total_time}")
    if s.precision not in _VALID_PRECISIONS:
        raise ConfigValidationError(
            f"solver.precision must be one of {_VALID_PRECISIONS}, got '{s.precision}'"
        )
    if not isinstance(s.cuda_graphs, bool):
        raise ConfigValidationError("solver.cuda_graphs must be a boolean")
    if type(s.adaptive) is not bool:
        raise ConfigValidationError("solver.adaptive must be a boolean")
    if s.adaptive:
        from polarism.solver.tableaus import TABLEAUS

        if not solver_capabilities(s.method).adaptive:
            raise ConfigValidationError(f"solver.method={s.method!r} does not support solver.adaptive")
        if TABLEAUS[s.tableau].embedded_order is None:
            raise ConfigValidationError("solver.adaptive requires an embedded solver.tableau")
        if cfg.noise.enabled and cfg.noise.stochastic != "none":
            raise ConfigValidationError("solver.adaptive requires stochastic noise off")
        try:
            absorption = available_absorptions.lookup(cfg.boundary_condition.absorption)
        except ValueError as exc:
            raise ConfigValidationError(f"boundary_condition.absorption: {exc}") from exc
        if not absorption.after_step_is_noop:
            raise ConfigValidationError("solver.adaptive requires absorption.after_step_is_noop")
        for name, positive in (("rtol", True), ("atol", False), ("dt_max", True)):
            value = getattr(s, name)
            if value is None and name == "dt_max":
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or (value <= 0 if positive else value < 0):
                raise ConfigValidationError(f"solver.{name} must be {'> 0' if positive else '>= 0'} and finite")
        if s.precision == "single" and s.rtol < 1e-5:
            raise ConfigValidationError("solver.rtol must be >= 1e-5 in single precision")


def _validate_result(cfg: Config) -> None:
    r = cfg.result
    if cfg.grid.ndim == 1 and (r.real_time_view or r.animate):
        raise ConfigValidationError("visualization of 1D runs is not supported yet")
    if type(r.view_member) is not int or r.view_member < 0:
        raise ConfigValidationError("result.view_member must be a nonnegative integer")
    for field, names, registry in (("formats", r.formats, available_storages),
                                   ("observables", r.observables, available_observables)):
        if not isinstance(names, (tuple, list)) or any(not isinstance(name, str) for name in names):
            raise ConfigValidationError(f"result.{field} must be a tuple of names")
        for name in names:
            try:
                registry.lookup(name)
            except ValueError as exc:
                raise ConfigValidationError(f"result.{field}: {exc}") from exc
    if cfg.grid.ndim == 1:
        for name in r.observables:
            if name in TWO_DIMENSIONAL_OBSERVABLES:
                raise ConfigValidationError(
                    f"result.observables: {name!r} requires a 2D grid, got grid.ndim=1"
                )
    if not isinstance(r.compression, str) or r.compression not in {"none", "lzf", "gzip"}:
        raise ConfigValidationError("result.compression must be one of none, lzf, gzip")
    if type(r.compression_level) is not int or not 0 <= r.compression_level <= 9:
        raise ConfigValidationError("result.compression_level must be an integer in [0, 9]")
    if not isinstance(r.save_psi, bool):
        raise ConfigValidationError("result.save_psi must be a boolean")
    if r.save_every is not None:
        _validate_time_multiple("result.save_every", r.save_every, cfg.solver.dt)
    if not isinstance(r.accumulators, dict):
        raise ConfigValidationError("result.accumulators must map names to parameter mappings")
    for name, params in r.accumulators.items():
        try:
            accumulator = available_accumulators.lookup(name)
        except ValueError as exc:
            raise ConfigValidationError(f"result.accumulators: {exc}") from exc
        if not isinstance(params, dict):
            raise ConfigValidationError(f"result.accumulators.{name} must be a parameter mapping")
        unknown = set(params) - {"start", "stop", "every"} - accumulator.parameter_keys
        if unknown:
            raise ConfigValidationError(
                f"result.accumulators.{name}: unknown keys {sorted(unknown)}; "
                f"registered accumulators: {sorted(available_accumulators)}"
            )
        for key in ("start", "every", "stop"):
            value = params.get(key)
            if value is None:
                continue
            if key in {"start", "stop"} and value == 0 and type(value) in (int, float):
                continue
            _validate_time_multiple(f"result.accumulators.{name}.{key}", value, cfg.solver.dt)
        if params.get("stop") is not None and params["stop"] < params.get("start", 0):
            raise ConfigValidationError(f"result.accumulators.{name}.stop must be >= start")
        if name in {"spectrum-k", "spectrum-x"}:
            segment = params.get("segment", 1024)
            if type(segment) is not int or segment < 8 or segment % 2:
                raise ConfigValidationError(f"result.accumulators.{name}.segment must be an even integer >= 8")
            if "y" in params:
                y = params["y"]
                if cfg.grid.ndim == 1:
                    raise ConfigValidationError(f"result.accumulators.{name}.y requires a 2D grid")
                if isinstance(y, bool) or not isinstance(y, (int, float)) or not math.isfinite(y):
                    raise ConfigValidationError(f"result.accumulators.{name}.y must be a finite number in µm")
            start = round(params.get("start", 0) / cfg.solver.dt)
            stop = params.get("stop")
            end = round(min(stop if stop is not None else cfg.solver.total_time,
                            cfg.solver.total_time) / cfg.solver.dt)
            every = round((params.get("every") or r.save_every or cfg.solver.dt) / cfg.solver.dt)
            if end < start or (end - start) // every + 1 < segment:
                raise ConfigValidationError(f"result.accumulators.{name} requires at least {segment} samples")
    if r.batch_size < 1:
        raise ConfigValidationError(f"result.batch_size must be >= 1, got {r.batch_size}")


def _validate_checkpoint(cfg: Config) -> None:
    c = cfg.checkpoint
    if isinstance(c.every, bool) or not isinstance(c.every, (int, float)) or not math.isfinite(c.every):
        raise ConfigValidationError("checkpoint.every must be a nonnegative finite time in ps")
    if c.every != 0:
        _validate_time_multiple("checkpoint.every", c.every, cfg.solver.dt)
    for name in ("path", "resume_from"):
        value = getattr(c, name)
        if value is not None and (not isinstance(value, str) or not value):
            raise ConfigValidationError(f"checkpoint.{name} must be a nonempty path or None")
    if not isinstance(c.on_signal, bool):
        raise ConfigValidationError("checkpoint.on_signal must be a boolean")


def _validate_stop(cfg: Config) -> None:
    s = cfg.stop
    if type(s.steady_state) is not bool:
        raise ConfigValidationError("stop.steady_state must be a boolean")
    if isinstance(s.rtol, bool) or not isinstance(s.rtol, (int, float)) or not math.isfinite(s.rtol) or s.rtol <= 0:
        raise ConfigValidationError("stop.rtol must be a positive finite number")
    if s.steady_state:
        _validate_time_multiple("stop.check_every", s.check_every, cfg.solver.dt)
    if isinstance(s.min_time, bool) or not isinstance(s.min_time, (int, float)) or not math.isfinite(s.min_time) or s.min_time < 0:
        raise ConfigValidationError("stop.min_time must be a nonnegative finite time in ps")


def _validate_sweep(cfg: Config) -> None:
    sweep = cfg.sweep
    for name in ("batch_size", "max_batch"):
        value = getattr(sweep, name)
        if value is not None and (type(value) is not int or value < 1):
            raise ConfigValidationError(f"sweep.{name} must be a positive integer or None")
    if not 0 < sweep.memory_fraction <= 1:
        raise ConfigValidationError("sweep.memory_fraction must be in (0, 1]")


def _validate_boundary(cfg: Config) -> None:
    bc = cfg.boundary_condition
    if bc.strength < 0.0:
        raise ConfigValidationError(
            f"boundary_condition.strength must be >= 0, got {bc.strength}"
        )
    if not (0.0 <= bc.mask_width_percent <= 0.5):
        raise ConfigValidationError(
            f"boundary_condition.mask_width_percent must be in [0, 0.5], "
            f"got {bc.mask_width_percent}"
        )
    try:
        available_absorptions.lookup(bc.absorption)
    except ValueError as exc:
        raise ConfigValidationError(f"boundary_condition.absorption: {exc}") from exc
    if bc.absorption != "no-absorption" and bc.profile_type not in _VALID_PROFILE_TYPES:
        raise ConfigValidationError(
            f"boundary_condition.profile_type='{bc.profile_type}' is not recognised. "
            f"Valid values: {sorted(_VALID_PROFILE_TYPES)}."
        )


def _validate_potential(cfg: Config) -> None:
    potential = cfg.potential
    try:
        create_envelope(potential.envelope)
    except ValueError as exc:
        raise ConfigValidationError(f"potential.envelope: {exc}") from exc
    if potential.potential_type == "profile":
        if not potential.profile:
            raise ConfigValidationError("potential.profile is required for potential_type='profile'")
        try:
            validate_profile_spec(potential.profile, cfg.grid.ndim)
        except ValueError as exc:
            raise ConfigValidationError(f"potential.profile: {exc}") from exc


def _validate_drive(cfg: Config) -> None:
    drive = cfg.drive
    if not isinstance(drive.polarization, (list, tuple)) or len(drive.polarization) != 2:
        raise ConfigValidationError("drive.polarization must contain two complex amplitudes")
    try:
        polarization = [complex(value) for value in drive.polarization]
    except (TypeError, ValueError) as exc:
        raise ConfigValidationError("drive.polarization must contain two complex amplitudes") from exc
    if not all(math.isfinite(value.real) and math.isfinite(value.imag) for value in polarization) or sum(abs(value) ** 2 for value in polarization) == 0:
        raise ConfigValidationError("drive.polarization must have finite, nonzero norm")
    if any(isinstance(value, complex) for value in drive.polarization):
        drive.polarization = [str(value) if isinstance(value, complex) else value for value in drive.polarization]
    if type(drive.enabled) is not bool:
        raise ConfigValidationError("drive.enabled must be a boolean")
    for name in ("amplitude", "energy", "kx", "ky"):
        value = getattr(drive, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ConfigValidationError(f"drive.{name} must be a finite number")
    if cfg.grid.ndim == 1 and drive.ky != 0.0:
        raise ConfigValidationError("drive.ky must be zero on a 1D grid")
    try:
        validate_profile_spec(drive.profile, cfg.grid.ndim)
        create_envelope(drive.envelope)
    except ValueError as exc:
        raise ConfigValidationError(f"drive profile/envelope: {exc}") from exc


def _validate_reservoir(cfg: Config) -> None:
    """Check the optional number of reservoir spin channels."""
    if (cfg.reservoir.components is not None and
            (type(cfg.reservoir.components) is not int or cfg.reservoir.components not in (1, 2))
            or cfg.physics.spin == "scalar" and cfg.reservoir.components == 2):
        raise ConfigValidationError("reservoir.components must be 1 or 2 and cannot exceed condensate components")


def _validate_laser(cfg: Config) -> None:
    laser = cfg.laser
    if not isinstance(laser.entry_overrides, Mapping):
        raise ConfigValidationError("laser.entry_overrides must be a mapping")
    if laser.entry_overrides and laser.mode != "multiple":
        raise ConfigValidationError("laser.entry_overrides requires laser.mode='multiple'")
    for index, overrides in laser.entry_overrides.items():
        if type(index) is not int or index < 0:
            raise ConfigValidationError("laser.entry_overrides keys must be non-negative integers")
        if not isinstance(overrides, Mapping):
            raise ConfigValidationError("laser.entry_overrides values must be mappings")
    if cfg.reservoir.reservoir_type == "none" and (laser.P0 != 0 or laser.n_pulses > 0 or laser.mode == "multiple"):
        warnings.warn("Incoherent laser pump has no reservoir to feed when reservoir_type='none'.",
                      UserWarning, stacklevel=2)
    _validate_laser_values(laser, cfg.grid.ndim, validate_profile=laser.mode == "single")


def _validate_laser_values(laser: LaserParameters, ndim: int, *, validate_profile: bool) -> None:
    """Validate a resolved laser against the configured spatial dimension.

    Parameters
    ----------
    laser : LaserParameters
        Resolved laser settings; widths are in um or ps.
    ndim : int
        Spatial dimension, 1 or 2.
    validate_profile : bool
        Whether to validate a profile laser specification.

    Raises
    ------
    ConfigValidationError
        If a laser parameter is invalid.
    """
    if isinstance(laser.circular_polarization, bool) or not isinstance(laser.circular_polarization, (int, float)) or not math.isfinite(laser.circular_polarization) or not -1 <= laser.circular_polarization <= 1:
        raise ConfigValidationError("laser.circular_polarization must be in [-1, 1]")
    if laser.sigma_space <= 0.0:
        raise ConfigValidationError(
            f"laser.sigma_space must be > 0, got {laser.sigma_space}"
        )
    if laser.laser_type == "pulse-gaussian":
        if laser.sigma_time <= 0.0:
            raise ConfigValidationError(
                f"laser.sigma_time must be > 0 for laser_type='pulse-gaussian', "
                f"got {laser.sigma_time}"
            )
        if laser.cutoff_sigma <= 0.0:
            raise ConfigValidationError(
                f"laser.cutoff_sigma must be > 0, got {laser.cutoff_sigma}"
            )
        if laser.n_pulses < 0:
            raise ConfigValidationError(
                f"laser.n_pulses must be >= 0, got {laser.n_pulses}"
            )
        if (isinstance(laser.pulse_separation, bool)
                or not isinstance(laser.pulse_separation, (int, float))
                or not math.isfinite(laser.pulse_separation)
                or laser.pulse_separation <= 0.0):
            raise ConfigValidationError(
                f"laser.pulse_separation must be positive and finite for laser_type='pulse-gaussian', "
                f"got {laser.pulse_separation}"
            )
    if laser.power_definition not in _VALID_POWER_DEFINITIONS:
        raise ConfigValidationError(
            f"laser.power_definition='{laser.power_definition}' is not recognised. "
            f"Valid values: {sorted(_VALID_POWER_DEFINITIONS)}."
        )
    if validate_profile and laser.laser_type == "profile":
        if laser.power_definition != "peak_amplitude":
            raise ConfigValidationError("laser_type='profile' requires power_definition='peak_amplitude'")
        if not laser.profile:
            raise ConfigValidationError("laser.profile is required for laser_type='profile'")
        try:
            validate_profile_spec(laser.profile, ndim)
            create_envelope(laser.envelope)
        except ValueError as exc:
            raise ConfigValidationError(f"laser profile/envelope: {exc}") from exc


def _dx_min(cfg: Config) -> float:
    g = cfg.grid
    if g.ndim == 1:
        return g.lx / (g.nx if grid_boundary(g.grid_type) == "periodic" else max(g.nx - 1, 1))
    if grid_boundary(g.grid_type) == "periodic":
        dx = g.lx / g.nx
        dy = g.ly / g.ny
    else:
        dx = g.lx / max(g.nx - 1, 1)
        dy = g.ly / max(g.ny - 1, 1)
    return min(dx, dy)


def _diffusion_dt_limit(dx_min: float, diffusion_coeff: float) -> float:
    """Conservative RK4 limit for 2D explicit diffusion with a five-point stencil."""
    return (_RK4_NEG_REAL_AXIS_LIMIT / 8.0) * dx_min ** 2 / diffusion_coeff


def _warn_explicit_stability(cfg: Config) -> None:
    if cfg.solver.method not in _EXPLICIT_FDM_SOLVERS:
        return

    dx_min = _dx_min(cfg)
    p = cfg.physics
    dt = cfg.solver.dt

    dt_kinetic = math.sqrt(2.0) * p.m_eff * dx_min ** 2 / (2.0 * p.hbar)
    if dt > dt_kinetic:
        warnings.warn(
            f"solver.dt={dt:.3g} may exceed the RK4 kinetic-term stability "
            f"threshold (~{dt_kinetic:.3g} for dx_min={dx_min:.3g}, "
            f"hbar={p.hbar}, m_eff={p.m_eff}). "
            "Consider reducing dt or switching to an implicit/spectral solver.",
            UserWarning,
            stacklevel=3,
        )

    diff_coeffs = {
        "reservoir_diffusion_I": getattr(p, "reservoir_diffusion_I", 0.0),
        "reservoir_diffusion_A": getattr(p, "reservoir_diffusion_A", 0.0),
        "reservoir_diffusion_R": getattr(p, "reservoir_diffusion_R", 0.0),
    }
    d_max = max(diff_coeffs.values())
    if d_max > 0.0:
        dt_diff = _diffusion_dt_limit(dx_min, d_max)
        if dt > dt_diff:
            active = ", ".join(f"{k}={v:.3g}" for k, v in diff_coeffs.items() if v > 0.0)
            warnings.warn(
                f"solver.dt={dt:.3g} exceeds the explicit reservoir-diffusion stability "
                f"threshold (~{dt_diff:.3g} for dx_min={dx_min:.3g}, D_max={d_max:.3g}). "
                f"Active diffusion coefficients: {active}. "
                "Reduce dt or disable diffusion terms for this solver.",
                UserWarning,
                stacklevel=3,
            )

    eta = getattr(p, "kinetic_relaxation_eta", 0.0)
    if eta > 0.0:
        r = getattr(p, "R", 0.0)
        gamma_c = getattr(p, "gamma_C", 0.0)
        n_threshold = (gamma_c / r) if r > 0.0 else 1.0
        n_active_ref = max(1.0, n_threshold)
        d_eta = eta * n_active_ref * p.hbar / (2.0 * p.m_eff)
        dt_eta = _diffusion_dt_limit(dx_min, d_eta)
        if dt > dt_eta:
            density_note = (
                f"max(1, gamma_C/R)={n_active_ref:.3g}"
                if r > 0.0
                else "1 because R=0"
            )
            warnings.warn(
                f"solver.dt={dt:.3g} exceeds the stability threshold imposed by "
                f"kinetic_relaxation_eta={eta:.3g} (~{dt_eta:.3g} for "
                f"dx_min={dx_min:.3g}, D_eta={d_eta:.3g}). "
                f"D_eta uses conservative n_active_ref={density_note} "
                f"(condensation-threshold reservoir density); actual instability onset "
                f"scales with max(n_active) at runtime. "
                "Reduce dt or eta.",
                UserWarning,
                stacklevel=3,
            )
