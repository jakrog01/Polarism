"""Simulation config dataclasses."""
from dataclasses import asdict, dataclass, field, fields
from difflib import get_close_matches
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def _yaml_safe(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, complex):
        return str(value)
    if isinstance(value, dict):
        return {_yaml_safe(key): _yaml_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_yaml_safe(item) for item in value]
    return value


def unknown_field_message(owner: str, name: str, known) -> str:
    """Build an error message for an undeclared config key.

    Parameters
    ----------
    owner : str
        Section name, or "Config" for a top-level key.
    name : str
        Unrecognized field name.
    known : iterable of str
        Declared field names used for case-insensitive and fuzzy suggestions.

    Returns
    -------
    str
        Error text naming the key and up to three close alternatives.
    """
    known = list(known)
    matches = [item for item in known if item.lower() == name.lower()]
    matches += [item for item in get_close_matches(name, known, n=3, cutoff=0.6) if item not in matches]
    hint = f"; did you mean {', '.join(repr(item) for item in matches)}?" if matches else ""
    key = name if owner == "Config" else f"{owner}.{name}"
    return f"Unknown config key '{key}'{hint}"


class StrictFields:
    """Reject assignment to attributes that are not declared dataclass fields."""

    def __setattr__(self, name, value):
        if name not in self.__dataclass_fields__:
            owner = _SECTION_NAMES.get(type(self), type(self).__name__)
            raise AttributeError(unknown_field_message(owner, name, self.__dataclass_fields__))
        object.__setattr__(self, name, value)


@dataclass
class GridParameters(StrictFields):
    """Configure the spatial mesh and boundary convention.

     Coordinates are in um, with x as the last array axis and y as the
     second-to-last axis for two-dimensional fields.

     Attributes
     ----------
     nx : int
         Number of x samples, default 256.
     ny : int
         Number of y samples in 2D, default 256.
     lx : float
         x box length in um, default 100.
     ly : float
         y box length in um in 2D, default 100.
     grid_type : str
         Registered grid name; built-ins are "periodic" and
         "closed-interval"; default "periodic".
     ndim : int
         Number of spatial axes, 1 or 2; default 2.
     extra : dict[str, Any]
         Extra grid plugin settings; default empty mapping.
    """
    nx: int = 256
    ny: int = 256
    lx: float = 100.0
    ly: float = 100.0
    grid_type: str = "periodic"
    ndim: int = 2
    extra: dict[str, Any] = field(default_factory=dict)



@dataclass
class PhysicsConstants(StrictFields):
    """Specify coefficients in the condensate and reservoir equations.

     Rates describe population decay; the condensate amplitude equation
     uses gamma_C/2. Densities are in inverse um squared.

     Attributes
     ----------
     hbar : float
         Reduced Planck constant in meV ps; default 0.6582119514.
     m_eff : float
         Effective mass in meV ps^2 um^-2; default 0.284.
     gamma_R : float
         Single reservoir population decay rate in 1/ps; default 0.005.
     gamma_C : float
         Condensate population decay rate in 1/ps; default 0.083.
     g_C : float
         Same-spin condensate interaction in meV um^2; default 0.001.
     g_R : float
         Active reservoir energy shift per density in meV um^2; default 0.002.
     g_I : float
         Inactive reservoir energy shift per density in meV um^2; default 0.
     gamma_I : float
         Inactive reservoir decay rate in 1/ps; default 0.001.
     gamma_A : float
         Active reservoir decay rate in 1/ps; default 0.005.
     R : float
         Stimulated reservoir-to-condensate scattering in um^2/ps; default 0.02.
     R_IA : float
         Inactive-to-active reservoir transfer in 1/ps; default 0.05.
     R_AI : float
         Active-to-inactive reservoir transfer in 1/ps; default 0.0025.
     kappa : float
         Quadratic inactive-to-active transfer in um^2/ps; default 0.05.
     kinetic_relaxation_eta : float
         Active-density-dependent kinetic relaxation in um^2 for 2D and um
         for 1D; default 0.
     reservoir_diffusion_I : float
         Inactive reservoir diffusion in um^2/ps; default 0.
     reservoir_diffusion_A : float
         Active reservoir diffusion in um^2/ps; default 0.
     reservoir_diffusion_R : float
         Single reservoir diffusion in um^2/ps; default 0.
     dispersion : str
         Registered kinetic dispersion; default "parabolic".
     spin : str
         "scalar" or "spinor" condensate; default "scalar".
     alpha_2 : float
         Opposite-spin interaction in meV um^2; default 0.
     zeeman : float
         Spin splitting energy in meV; default 0.
     te_tm : float
         TE-TM coupling coefficient in meV um^2; default 0.
    """
    hbar: float = 0.6582119514
    m_eff: float = 0.284
    gamma_R: float = 0.005
    gamma_C: float = 0.083
    g_C: float = 0.001
    g_R: float = 0.002
    g_I: float = 0.0
    gamma_I: float = 0.001
    gamma_A: float = 0.005
    R: float = 0.02
    R_IA: float = 5e-2
    R_AI: float = 2.5e-3
    kappa: float = 0.05
    kinetic_relaxation_eta: float = 0.0
    reservoir_diffusion_I: float = 0.0
    reservoir_diffusion_A: float = 0.0
    reservoir_diffusion_R: float = 0.0
    dispersion: str = "parabolic"
    spin: str = "scalar"
    alpha_2: float = 0.0
    zeeman: float = 0.0
    te_tm: float = 0.0


@dataclass
class NoiseParameters(StrictFields):
    """Configure initial fluctuations and stochastic field increments.

     Attributes
     ----------
     enabled : bool
         Enable initial noise; default True.
     seed : int or None
         Random generator seed; None selects an unspecified seed by default.
     initial : str
         Initial noise mode: "none", "legacy_positive_uniform",
         "complex_gaussian_zero_mean", or "filtered_complex_gaussian";
         default "complex_gaussian_zero_mean".
     initial_amplitude : float
         Scale of initial field fluctuations in the field's units; default 0.001.
     initial_k_cutoff_um : float or None
         Wave-number cutoff in 1/um for filtered noise; default None.
     stochastic : str
         Per-step noise mode; default "none".
     stochastic_strength : float
         Dimensionless multiplier for stochastic increments; default 1.
    """
    enabled: bool = True
    seed: int | None = None
    initial: str = "complex_gaussian_zero_mean"
    initial_amplitude: float = 1e-3
    initial_k_cutoff_um: float | None = None
    stochastic: str = "none"
    stochastic_strength: float = 1.0


@dataclass
class InitialConditionParameters(StrictFields):
    """Select the deterministic starting condensate field.

     Attributes
     ----------
     type : str
         Registered initial condition; built-ins are "zero", "plane-wave",
         "vortex", and "file"; default "zero".
     amplitude : float
         Field amplitude in sqrt(1/um^2); default 1.
     x0 : float
         Vortex center x in um; default 0.
     y0 : float
         Vortex center y in um; default 0.
     kx : float
         Plane-wave x wave number in 1/um; default 0.
     ky : float
         Plane-wave y wave number in 1/um; default 0.
     charge : int
         Vortex winding number; default 1.
     core_width : float
         Vortex core scale in um; default 1.
     path : str or None
         Source .npy, .h5, or .hdf5 path for "file"; default None.
     frame : int
         Saved result frame index, with -1 the last; default -1.
     extra : dict[str, Any]
         Plugin-specific initial-condition values; default empty mapping.
    """
    type: str = "zero"
    amplitude: float = 1.0
    x0: float = 0.0
    y0: float = 0.0
    kx: float = 0.0
    ky: float = 0.0
    charge: int = 1
    core_width: float = 1.0
    path: str | None = None
    frame: int = -1
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class BoundaryConditionParameters(StrictFields):
    """Configure absorption near the simulation boundary.

     Attributes
     ----------
     profile_type : str
         Boundary shape, "sin2" or "parabolic"; default "sin2".
     strength : float
         Absorption strength, interpreted by the selected absorption plugin;
         default 1.
     absorption : str
         Registered absorption implementation; default "no-absorption".
     mask_width_percent : float
         Fraction of samples occupied by the mask on each edge; default 0.2.
    """
    profile_type: str = "sin2"
    strength: float = 1.0
    absorption: str = "no-absorption"
    mask_width_percent: float = 0.2


@dataclass
class PotentialParameters(StrictFields):
    """Configure the external energy landscape.

     Attributes
     ----------
     potential_type : str
         Registered potential implementation; default "zero".
     profile : dict[str, Any]
         Dimensionless spatial profile specification; default empty mapping.
     envelope : dict[str, Any]
         Dimensionless temporal envelope; default {"type": "constant"}.
     x1 : float
         First legacy well center x in um; default -2.
     y1 : float
         First legacy well center y in um; default 0.
     x2 : float
         Second legacy well center x in um; default 2.
     y2 : float
         Second legacy well center y in um; default 0.
     V1 : float
         First well energy in meV; default -0.002.
     V2 : float
         Second well energy in meV; default -0.0022.
     w1 : float
         First well width in um; default 1.5.
     w2 : float
         Second well width in um; default 1.5.
     order : float
         Well shape exponent, dimensionless; default 2.
    """
    potential_type: str = "zero"
    profile: dict[str, Any] = field(default_factory=dict)
    envelope: dict[str, Any] = field(default_factory=lambda: {"type": "constant"})
    x1: float = -2.0
    y1: float = 0.0
    x2: float = 2.0
    y2: float = 0.0
    V1: float = -2.0e-3
    V2: float = -2.2e-3
    w1: float = 1.5
    w2: float = 1.5
    order: float = 2.0


@dataclass
class LaserParameters(StrictFields):
    """Configure incoherent pumping of the reservoir.

     Attributes
     ----------
     expose_results : bool
         Include pump output in results; default True.
     mode : str
         "single" or "multiple" pump entries; default "single".
     config_file : str or None
         Multiple-entry configuration path; default None.
     entry_overrides : dict[int, dict[str, Any]]
         Overrides keyed by nonnegative entry index; default empty mapping.
     laser_type : str
         Registered pump type; default "pulse-gaussian".
     profile : dict[str, Any]
         Spatial profile spec for profile pumps; default empty mapping.
     envelope : dict[str, Any]
         Temporal envelope spec; default {"type": "constant"}.
     P0 : float
         Pump amplitude in density per ps for the selected reservoir; default 0.4.
     circular_polarization : float
         Spin pump imbalance in [-1, 1]; default 0.
     Pmax : float or None
         Strength of every pulse after the first; None uses P0. May be below P0.
     x0 : float
         Spatial pulse center x in um; default 0.
     y0 : float
         Spatial pulse center y in um; default 0.
     sigma_space : float
         Spatial Gaussian width in um; default 15.
     sigma_time : float
         Temporal Gaussian width in ps; default 0.1.
     pulse_separation : float
         Positive pulse spacing in ps for every pulse-gaussian laser; default 0.6.
     cutoff_sigma : float
         Temporal truncation radius in standard deviations; default 3.
     delay : float
         Pulse train offset in ps; default 0.
     n_pulses : int
         Number of pulses, with 0 selecting an unlimited train; default 0.
     power_definition : str
         "peak_amplitude" or "pulse_energy"; default "peak_amplitude".
     extra : dict[str, Any]
         Plugin-specific pump settings; default empty mapping.
    """
    expose_results: bool = True
    mode: str = "single"
    config_file: str | None = None
    entry_overrides: dict[int, dict[str, Any]] = field(default_factory=dict)
    laser_type: str = "pulse-gaussian"
    profile: dict[str, Any] = field(default_factory=dict)
    envelope: dict[str, Any] = field(default_factory=lambda: {"type": "constant"})
    P0: float = 0.4
    circular_polarization: float = 0.0
    Pmax: float | None = None
    x0: float = 0.0
    y0: float = 0.0
    sigma_space: float = 15.0
    sigma_time: float = 0.1
    pulse_separation: float = 0.6
    cutoff_sigma: float = 3.0
    delay: float = 0.0
    n_pulses: int = 0
    power_definition: str = "peak_amplitude"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class DriveParameters(StrictFields):
    """Configure a coherent source in its rotating frame.

     Attributes
     ----------
     enabled : bool
         Enable coherent driving; default False.
     amplitude : float
         Coherent source amplitude in energy times field units; default 0.
     energy : float
         Rotating-frame pump energy in meV; default 0.
     kx : float
         Drive x wave number in 1/um; default 0.
     ky : float
         Drive y wave number in 1/um; default 0.
     polarization : list[complex]
         Two complex spin amplitudes with nonzero norm; default [1, 0].
     profile : dict[str, Any]
         Dimensionless spatial profile spec; default {"type": "uniform"}.
     envelope : dict[str, Any]
         Dimensionless time envelope spec; default {"type": "constant"}.
    """
    enabled: bool = False
    amplitude: float = 0.0
    energy: float = 0.0
    kx: float = 0.0
    ky: float = 0.0
    polarization: list[complex] = field(default_factory=lambda: [1, 0])
    profile: dict[str, Any] = field(default_factory=lambda: {"type": "uniform"})
    envelope: dict[str, Any] = field(default_factory=lambda: {"type": "constant"})


@dataclass
class ReservoirParameters(StrictFields):
    """Choose reservoir dynamics and output exposure.

     Attributes
     ----------
     expose_results : bool
         Include reservoir densities in results; default True.
     reservoir_type : str
         Registered reservoir model; default "double".
     components : int or None
         Reservoir spin channels, 1 or 2, or None for automatic choice;
         default None.
     extra : dict[str, Any]
         Plugin-specific reservoir settings; default empty mapping.
    """
    expose_results: bool = True
    reservoir_type: str = "double"
    components: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class SolverParameters(StrictFields):
    """Configure the time integrator and its precision.

    Attributes
    ----------
    total_time : float
        Requested simulation duration in ps; default 5.
    dt : float
        Nominal integration step in ps; default 0.001.
    method : str
        Registered solver name; the default is ``"rk4-fdm"``.
    tableau : str
        Runge–Kutta tableau name; the default is ``"rk4"``.
    precision : str
        ``"single"`` or ``"double"`` floating-point precision.
    laplacian : str
        Finite-difference stencil name; the default is ``"five-point"``.
    cuda_graphs : bool
        Whether supported CUDA solvers use graph execution; default True.
    adaptive : bool
        Whether the chosen solver attempts adaptive steps; default False.
    rtol : float
        Relative adaptive error tolerance, dimensionless; default 1e-6.
    atol : float
        Absolute adaptive error tolerance in field units; default 1e-8.
    dt_max : float or None
        Optional maximum adaptive step in ps; default None.
    k_max_um : float or None
        Optional radial Fourier cutoff in 1/um for fixed-step scalar Lawson solvers.
    """
    total_time: float = 5.0
    dt: float = 1e-3
    method: str = "rk4-fdm"
    tableau: str = "rk4"
    precision: str = "double"
    laplacian: str = "five-point"
    cuda_graphs: bool = True
    adaptive: bool = False
    rtol: float = 1e-6
    atol: float = 1e-8
    dt_max: float | None = None
    k_max_um: float | None = None


@dataclass
class ResultParameters(StrictFields):
    """Configure recorded fields, observables, and visual output.

     Attributes
     ----------
     real_time_view : bool
         Show a live field view; default False.
     view_member : int
         Batch member displayed in the live view; default 0.
     real_time_refresh_interval : float
         Live view update interval in ps; default 0.1.
     save_results : bool
         Enable result persistence; default False.
     save_hdf5 : bool
         Enable HDF5 output; default False.
     save_json : bool
         Enable JSON output; default False.
     save_npy : bool
         Enable NumPy output; default False.
     formats : tuple[str, ...]
         Registered output formats; default empty tuple.
     observables : tuple[str, ...]
         Named observables to calculate; default empty tuple.
     accumulators : dict[str, dict]
         Accumulator names and options; default empty mapping.
     compression : str
         Output compression method; default "none".
     compression_level : int
         Compression level; default 4.
     save_psi : bool
         Save condensate field frames; default False.
     save_every : float or None
         Field save interval in ps; default None.
     batch_size : int
         Buffered output frame count; default 1000.
     output_directory : str
         Destination directory; default "simulation_results".
     animate : bool
         Render an animation; default False.
     animation_fps : int
         Animation frames per second; default 8.
     animation_fields : tuple[str, ...]
         Field names to animate; default empty tuple.
     animation_backend : str
         Animation renderer; default "auto".
     animation_encoder : str
         Video encoder; default "h264_nvenc".
     animation_output : str or None
         Explicit animation path; default None.
    """
    real_time_view: bool = False
    view_member: int = 0
    real_time_refresh_interval: float = 0.1
    save_results: bool = False
    save_hdf5: bool = False
    save_json: bool = False
    save_npy: bool = False
    formats: tuple[str, ...] = ()
    observables: tuple[str, ...] = ()
    accumulators: dict[str, dict] = field(default_factory=dict)
    compression: str = "none"
    compression_level: int = 4
    save_psi: bool = False
    save_every: float | None = None
    batch_size: int = 1000
    output_directory: str = "simulation_results"
    animate: bool = False
    animation_fps: int = 8
    animation_fields: tuple[str, ...] = ()
    animation_backend: str = "auto"
    animation_encoder: str = "h264_nvenc"
    animation_output: str | None = None


@dataclass
class ComputeEngineParameters(StrictFields):
    """Choose CPU or GPU array execution.

     Attributes
     ----------
     use_gpu : bool
         Select GPU execution; default False.
     gpu_device : int
         GPU device index; default 0.
    """
    use_gpu: bool = False
    gpu_device: int = 0


@dataclass
class CheckpointParameters(StrictFields):
    """Configure periodic and signal-triggered state snapshots.

     Attributes
     ----------
     every : float
         Snapshot interval in ps; 0 disables periodic saves by default.
     path : str or None
         Snapshot destination path; default None.
     resume_from : str or None
         Existing snapshot path to load; default None.
     on_signal : bool
         Save on supported termination signals; default True.
    """
    every: float = 0.0
    path: str | None = None
    resume_from: str | None = None
    on_signal: bool = True


@dataclass
class StopParameters(StrictFields):
    """Configure optional steady-state stopping.

     Attributes
     ----------
     steady_state : bool
         Enable steady-state detection; default False.
     rtol : float
         Relative change threshold, dimensionless; default 1e-6.
     check_every : float
         Time between checks in ps; default 10.
     min_time : float
         Earliest stopping time in ps; default 0.
    """
    steady_state: bool = False
    rtol: float = 1e-6
    check_every: float = 10.0
    min_time: float = 0.0


@dataclass
class SweepParameters(StrictFields):
    """Limit sweep batch size and device memory demand.

     Attributes
     ----------
     batch_size : int or None
         Requested members per batch; default None.
     memory_fraction : float
         Maximum GPU memory fraction to use, between 0 and 1; default 0.8.
     max_batch : int or None
         Maximum members per batch; default None.
    """
    batch_size: int | None = None
    memory_fraction: float = 0.8
    max_batch: int | None = None


@dataclass
class Config(StrictFields):
    """Collect all sections of one simulation setup.

     Each nested section is constructed with its own defaults.

     Attributes
     ----------
     grid : GridParameters
         Spatial mesh and boundary geometry; default GridParameters().
     boundary_condition : BoundaryConditionParameters
         Boundary absorption; default BoundaryConditionParameters().
     potential : PotentialParameters
         External energy potential; default PotentialParameters().
     drive : DriveParameters
         Coherent source; default DriveParameters().
     physics : PhysicsConstants
         Model coefficients; default PhysicsConstants().
     terms : dict[str, Any]
         Registered optional term parameters; default empty mapping.
     noise : NoiseParameters
         Initial and stochastic noise; default NoiseParameters().
     initial_condition : InitialConditionParameters
         Deterministic starting field; default InitialConditionParameters().
     laser : LaserParameters
         Incoherent reservoir pump; default LaserParameters().
     reservoir : ReservoirParameters
         Reservoir model; default ReservoirParameters().
     solver : SolverParameters
         Time integration; default SolverParameters().
     result : ResultParameters
         Recording and output; default ResultParameters().
     compute_engine : ComputeEngineParameters
         CPU or GPU selection; default ComputeEngineParameters().
     checkpoint : CheckpointParameters
         Snapshot and resume settings; default CheckpointParameters().
     stop : StopParameters
         Steady-state stopping; default StopParameters().
     sweep : SweepParameters
         Batch sizing; default SweepParameters().
    """
    grid: GridParameters = field(default_factory=GridParameters)
    boundary_condition: BoundaryConditionParameters = field(
        default_factory=BoundaryConditionParameters
    )
    potential: PotentialParameters = field(default_factory=PotentialParameters)
    drive: DriveParameters = field(default_factory=DriveParameters)
    physics: PhysicsConstants = field(default_factory=PhysicsConstants)
    terms: dict[str, Any] = field(default_factory=dict)
    noise: NoiseParameters = field(default_factory=NoiseParameters)
    initial_condition: InitialConditionParameters = field(
        default_factory=InitialConditionParameters
    )
    laser: LaserParameters = field(default_factory=LaserParameters)
    reservoir: ReservoirParameters = field(default_factory=ReservoirParameters)
    solver: SolverParameters = field(default_factory=SolverParameters)
    result: ResultParameters = field(default_factory=ResultParameters)
    compute_engine: ComputeEngineParameters = field(
        default_factory=ComputeEngineParameters
    )
    checkpoint: CheckpointParameters = field(default_factory=CheckpointParameters)
    stop: StopParameters = field(default_factory=StopParameters)
    sweep: SweepParameters = field(default_factory=SweepParameters)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        """Read and validate a nested YAML simulation setup.

        Parameters
        ----------
        path : str or pathlib.Path
            YAML input path.

        Returns
        -------
        Config
            Populated configuration with section defaults retained for
            omitted keys.

        Raises
        ------
        ValueError
            If the YAML root or a section is not a mapping or a key is
            unknown. ConfigValidationError from value validation propagates.
        """
        from polarism.config.validation import validate_config

        with open(path, encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        if not isinstance(data, dict):
            raise ValueError("Config YAML must be a mapping")
        cfg = cls()
        sections = {item.name for item in fields(cls)}
        for section, values in data.items():
            if section not in sections:
                raise ValueError(unknown_field_message("Config", section, sections))
            if not isinstance(values, dict):
                raise ValueError(f"Config section '{section}' must be a mapping")
            if section == "terms":
                cfg.terms = values
                continue
            target = getattr(cfg, section)
            known = {item.name for item in fields(target)}
            for name, value in values.items():
                if name not in known:
                    raise ValueError(unknown_field_message(section, name, known))
                if isinstance(getattr(target, name), tuple) and isinstance(value, list):
                    value = tuple(value)
                setattr(target, name, value)
        validate_config(cfg)
        return cfg

    def to_yaml(self, path: str | Path) -> Path:
        """Serialize every section, including defaults, as YAML.

        Parameters
        ----------
        path : str or pathlib.Path
            Output file path.

        Returns
        -------
        pathlib.Path
            Path of the written YAML file.
        """
        output = Path(path)
        data = _yaml_safe(asdict(self))
        with output.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(data, handle, sort_keys=False)
        return output


_SECTION_NAMES = {item.default_factory: item.name for item in fields(Config)
                  if isinstance(item.default_factory, type) and issubclass(item.default_factory, StrictFields)}
