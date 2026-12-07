# Pumps and reservoirs

Use `laser` for an incoherent pump `P` and `reservoir` for the exciton population it feeds. A two-dimensional continuous pump has units µm⁻² ps⁻¹.

```yaml
laser:
  laser_type: continuous-gaussian
  P0: 0.02
  sigma_space: 4.0
reservoir:
  reservoir_type: single
```

This gives a Gaussian pump with centre strength 0.02 µm⁻² ps⁻¹ and width 4 µm. It feeds a single active reservoir `n_R`.

## Choose a laser

| `laser_type` | Pump shape |
| --- | --- |
| `uniform` | Constant in space and time after `delay` |
| `continuous-gaussian` | Gaussian spot with width `sigma_space` |
| `continuous-exp-length` | Radial exponential with 1/e decay length `sigma_space` |
| `continuous-exp` | Legacy exponential `exp(-r/sigma_space²)` |
| `pulse-gaussian` | Repeated Gaussian pulses with spatial width `sigma_space` and temporal width `sigma_time` |
| `profile` | Registered [spatial profile and temporal envelope](profiles-and-envelopes.md) |

`x0` and `y0` shift the built-in laser centre in µm; `delay` shifts its start in ps. In 1D, the spatial profile is sampled at y = 0, so a nonzero `y0` lowers the sampled Gaussian peak. The pulse laser's first nominal peak occurs at `delay + cutoff_sigma × sigma_time`. `n_pulses: 0` leaves its pulse train unlimited. Its first pulse always has strength `P0`; every later pulse has strength `Pmax`. With `Pmax: null` (the default), later pulses also use `P0`. `Pmax` may be below `P0` and does not change the first pulse. Pulses add where their temporal support overlaps. For a profile laser, `P0` multiplies its spatial profile and envelope.

`power_definition: peak_amplitude` interprets `P0` as the first pulse's nominal local peak pump density at its spatial centre; overlapping pulses can raise the total above that value. For `pulse-gaussian`, `power_definition: pulse_energy` normalizes one pulse over the sampled grid and its truncated time envelope, so `P0` is the integrated dose of the first pulse and `Pmax` is the dose of each later pulse. In 2D the dose is the number of injected excitons per pulse, a dimensionless number. Use it when comparing pulse widths or spot sizes at fixed dose. Other laser types require `peak_amplitude`. See [Configuration reference](../reference/configuration.md) for the related fields.

To add pumps, set `laser.mode` to `multiple` and `laser.config_file` to a YAML file whose `lasers` list contains one mapping per pump, each with `laser_type`. The pump fields add. Each entry inherits unspecified fields from the top-level `laser` settings. Profile entries can have their own `profile` and `envelope` mappings. Use `laser.entry_overrides` to apply fields to individual entries by their zero-based index, such as `{1: {"delay": 0.2}}`. These values take precedence over the YAML entries. `circular_polarization` belongs only to the top-level `laser` settings and applies globally. Relative `config_file` paths resolve from the current working directory. Unknown built-in entry fields, fields with no effect for that type, and indices outside the list are errors.

For a five-pulse layout, set `laser.mode: multiple` and `laser.config_file` to the path of [examples/lasers_setup.yaml](https://github.com/jakrog01/Polarism/blob/master/examples/lasers_setup.yaml). Its entries place one broad pulse at `(10, 0)` µm and four narrower pulses around it; each entry lists its centre and spatial width.

## Choose a reservoir

| `reservoir_type` | Populations | Use |
| --- | --- | --- |
| `single` | Active `n_R` | One effective exciton reservoir |
| `double` | Inactive `n_I` and active `n_A` | Separate pump capture and condensate feeding |
| `quadratic-double` | Inactive `n_I` and active `n_R` | Nonlinear feeding proportional to κ`n_I²` |
| `none` | No reservoir | Coherent driving or free decay |

The default is `double`. For production studies use `quadratic-double`; keep `double` as a sanity-check and reference model. In `single`, the pump fills `n_R` directly. In `double`, the pump fills `n_I`, transfer at `R_IA` feeds `n_A`, and `R_AI` transfers back. In `quadratic-double`, κ`n_I²` feeds `n_R`. The active density supplies the gain and reservoir blueshift in the condensate equation. See [Physics](../explanation/physics.md) for the equations.

For spinor runs, the default is one reservoir population per circular component. Set `reservoir.components: 1` to share one population between the two fields. See [Spin and polarization](spin-and-polarization.md).
