# Output and results

Select frame observables and a storage format before a run. Read saved arrays with `load_results` for plotting or further analysis.

## Save and read a run

```python
import polarism as ps

cfg = ps.Config()
cfg.grid.nx = 64
cfg.grid.ny = 64
cfg.grid.lx = 60.0
cfg.grid.ly = 60.0
cfg.laser.laser_type = "continuous-gaussian"
cfg.laser.P0 = 0.3
cfg.laser.sigma_space = 6.0
cfg.solver.method = "ifrk-fft-cuda"
cfg.solver.tableau = "dop853"
cfg.solver.adaptive = True
cfg.solver.dt = 0.1
cfg.solver.total_time = 150.0
cfg.result.save_results = True
cfg.result.formats = ("hdf5",)
cfg.result.save_every = 1.0
cfg.result.observables = ("center-of-mass",)
controller = ps.SimulationController(cfg)
controller.run()
with ps.load_results(controller.run_directory) as result:
    density = result.fields["density"][:]
    norm = result.scalars["norm"][:]
    x, y, t = result.x, result.y, result.time
```

Here `x` and `y` are in µm, `t` is in ps, density is in µm⁻², and norm is dimensionless particle number. The initial state is recorded at its starting time. `save_every` is in ps and must be a positive multiple of `solver.dt`. If unset, frames are recorded every step. A stop tick is also recorded. Live view refreshes and animation frames do not add storage frames. Each run gets a timestamped directory under `result.output_directory`.

## Frame quantities

Every recorded frame includes `density` and `norm`. Set `result.save_psi` to retain the complex field for later phase analysis. Pump and reservoir fields are exposed when their component's `expose_results` setting permits it. The coherent drive adds a static `drive` field when enabled. Spinor runs also expose component densities, Stokes fields, and degree of polarization. Laser peak powers appear in the `P_lasers` scalar group. For exact dataset names, axes, units, and on-disk layout, see [Results format](../reference/results-format.md).

With reservoir output enabled, `single` writes field `nR` and scalar `nR_max`; `double` writes fields `nA`, `nI` and scalars `nA_max`, `nI_max`; `quadratic-double` writes fields `nR`, `nI` and scalars `nR_max`, `nI_max`. The `none` model writes no reservoir results. In sweeps, each `_max` scalar is computed per member.

Choose extra frame observables with `result.observables`:

| Name | Output | Meaning |
| --- | --- | --- |
| `center-of-mass` | `center_x`, `center_y` in µm | Density-weighted position; `center_y` exists only in 2D |
| `momentum-density` | `momentum_density` in µmᵈ | FFT-shifted instantaneous momentum density; `Σ n(k) Δkᵈ = N` |
| `current` | `current_x`, `current_y` | Probability current; `current_y` exists only in 2D |
| `angular-momentum` | `angular_momentum` in units of ħ per particle | Orbital angular momentum about the grid origin; 2D only |
| `vortices` | `vortex_charge`, `vortex_count` | Winding per plaquette and number of resolved vortices; 2D only |

Spinor center-of-mass, angular-momentum, vortex-count, and momentum-density outputs have `_plus` and `_minus` suffixes: for example, `vortex_count_plus` and `momentum_density_minus`. Spinors also save the full `momentum_density` and component-resolved `vortex_charge` fields. Spinor center-of-mass, angular-momentum, and vortex counts use each component's own density normalization; the component values are not additive totals. `momentum_density` has units µmᵈ in `d` spatial dimensions and obeys `Σ n(k) Δkᵈ = N`. The center of mass is a linear coordinate mean and angular momentum is measured about the grid origin; a packet crossing a periodic seam can give misleading values. The current uses `(ħ/m_eff) Im(ψ*∇ψ)`. `vortex_charge` uses phase winding around each plaquette; `vortex_count` ignores plaquettes whose corner densities are all below `10⁻³` of the peak density. A single plaquette may not resolve a charge-two vortex. For time averages, correlations, and spectra, use [Observables and spectra](observables-and-spectra.md). Custom observables and visitors are described in [Observable plugins](../plugins/observables.md).

## Storage choices

Use `result.formats` to select `hdf5` for long runs and lazy frame reads, `npy` for NumPy-based processing, or `json` for small debugging runs. HDF5 is uncompressed by default. `result.compression` accepts `none`, `lzf`, or `gzip`; compression saves disk space at the cost of write time. `result.save_psi` can greatly increase output size.

Storage queues device frames and writes them on a background thread. When the bounded queue fills, integration waits for storage. A storage error stops the run. `load_results` supports saved HDF5, NPY, and JSON results; HDF5 slices load only requested frames. Close a result or use a context manager to release file handles. A saved sweep returns a `SweepResults` view; see [Parameter sweeps](parameter-sweeps.md).

## Live plots and movies

Set `result.real_time_view: true` for an interactive 2D plot. `result.real_time_refresh_interval` is in simulation ps between display updates. For a 2D movie, set `result.animate: true` and choose `result.animation_fields` from result node names such as `density` and `pump`; unknown names raise an error. The default movie path is `animation.mp4` inside the run directory. A relative `result.animation_output` is resolved inside that directory and cannot escape it; an absolute path is used as given. The encoder replaces an existing filename extension with its own (`.mkv` for `ffv1`) or appends one when absent. `animation_fps` sets playback frames per second; movie duration is encoded frame count divided by this rate. The encoder is an external ffmpeg process. CPU fallback codecs may use 4:4:4 video that some browsers and players cannot play; use a compatible player if playback fails. See [Configuration reference](../reference/configuration.md) for output options.

A custom `ResultVisitor` can be added with `controller.add_visitor(visitor)` to process each recorded frame. See [Observable plugins](../plugins/observables.md) for the visitor interface.
