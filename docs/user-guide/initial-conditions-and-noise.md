# Initial conditions and noise

The starting field is the deterministic `initial_condition` plus `noise.initial` when noise is enabled. Use a fixed seed when comparing runs.

```yaml
initial_condition:
  type: vortex
  amplitude: 0.1
  charge: 1
  core_width: 2.0
noise:
  enabled: false
```

On a 2D grid, this starts a vortex with core width 2 µm and field amplitude 0.1 µm⁻¹. Disabling noise leaves this deterministic field intact.

## Choose a deterministic field

| `initial_condition.type` | Starting field |
| --- | --- |
| `zero` | No deterministic contribution; the default |
| `plane-wave` | `amplitude × exp[i(kx x + ky y)]` |
| `vortex` | Vortex with integer `charge`, centre `(x0, y0)` and `core_width`; 2D only |
| `file` | Field read from a `.npy`, results `.h5` or checkpoint file |

`amplitude` has units µm⁻¹ in 2D or µm⁻¹ᐟ² in 1D. Positions and core width are in µm; `kx` and `ky` are in rad µm⁻¹. On a periodic grid, choose `plane-wave` `kx` in multiples of `2π/lx` and, in 2D, `ky` in multiples of `2π/ly` to avoid a phase jump across the wrap. A single `vortex` has an edge seam on a periodic grid.

A file field must have shape `grid.shape` or `(2, *grid.shape)` for two spinor components; interpolation is not supported. In a spinor run, a one-component field is added only to the plus component. A scalar run rejects a two-component field. For results or checkpoint files, only member 0 is loaded; a scalar saved field uses component 0. For a results file, save `psi` with `result.save_psi: true`; `initial_condition.frame` selects a saved frame, with −1 meaning the last. Checkpoints ignore `frame`. The file's amplitude is used directly. See [Checkpoint and restart](checkpoint-and-restart.md) for continuing a full state.

## Choose initial noise

`noise.initial` accepts `none`, `complex_gaussian_zero_mean`, `filtered_complex_gaussian` and `legacy_positive_uniform`. The zero-mean Gaussian is the default, scaled to RMS `noise.initial_amplitude` in µm⁻¹ for 2D or µm⁻¹ᐟ² for 1D. The filtered mode removes Fourier modes above `initial_k_cutoff_um` in rad µm⁻¹, then restores the requested RMS; the cutoff must admit a nonzero mode. The legacy mode has a positive mean and seeds a uniform mode, so use it only to reproduce earlier runs. Set `noise.initial: none` to start with only the deterministic field, or `noise.enabled: false` to disable both initial and per-step noise.

`noise.seed` accepts an integer from 0 to 2⁶³−1. With `null`, Polarism draws a seed from operating-system entropy and records it for reproduction. The initial random field is drawn on the host, giving the same seeded field on CPU and GPU. Spinor components use separate streams derived from the same seed. For an ensemble, vary the seed in a [parameter sweep](parameter-sweeps.md). Zero-mean Gaussian initial noise requires at least two spatial cells when its amplitude is nonzero.

## Add stochastic Wigner increments

Set `noise.stochastic: wigner` to add a complex random increment after each solver step. For each real and imaginary part its scale is `sqrt[s (γ_C + Γ(x) + R n_active) dt / (4 ΔV)]`, where `s` is `noise.stochastic_strength`, `dt` is in ps, and `ΔV` is a cell length in µm for 1D or area in µm² for 2D. `n_active` is the active reservoir density in µm⁻¹ or µm⁻². `Γ(x)` is the density loss rate in ps⁻¹ of a built-in CAP or mask absorber, equal to its strength times its spatial profile; it is zero without absorption. The result has field-amplitude units.

A negative calculated variance, possible with a transient negative reservoir density, is clipped to zero before taking the square root.

An absorber removes density from the Wigner field, including its vacuum fluctuations. The matching spatial noise replenishes those fluctuations so the absorber does not create a vacuum deficit that travels into the domain. Each ensemble member's own `s` multiplies the noise for both spinor components.

On the fixed-step scalar Lawson solvers, `solver.k_max_um` keeps the initial field, dynamics, and noise in modes with `|k| ≤ k_max_um`. Set the same physical cutoff when comparing grid spacings. If `M` modes are kept in a domain of length or area `V`, the vacuum density for unit strength is `M/(2V)`. To start with that vacuum RMS at a given noise strength, set `noise.initial: filtered_complex_gaussian`, `noise.initial_k_cutoff_um = k_max_um`, and `noise.initial_amplitude = sqrt(strength * M / (2 V))`.

Plugin `rate` terms automatically add matched noise with local population rate `|2G|` for each term; separate gain and loss channels add. For a field-dependent rate this uses the field after the step. Kinetic relaxation adds coloured noise based on the solver's discrete Laplacian, weighted locally by the square root of the active density. Its vacuum matching is exact only for spatially constant active density; varying density makes it a local approximation. This requires a periodic grid when Wigner noise and nonzero `physics.kinetic_relaxation_eta` are combined. Energy terms add no noise.

Wigner increments use Philox counters keyed by seed, cell, step and stream. Spinor components and the separate local-rate and kinetic edge channels use distinct streams. The [physics page](../explanation/physics.md) explains the approximation and omitted corrections. Adaptive stepping requires stochastic noise off; see [Solvers and time stepping](solvers-and-time-stepping.md). The full set of noise defaults and limits is in [Configuration reference](../reference/configuration.md).
