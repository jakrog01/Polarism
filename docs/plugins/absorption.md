# Absorption strategy plugins

## When to write one

Write an absorption strategy for a new boundary damping profile or a
potential-based absorbing term. The strategy is wrapped by
`BoundaryCondition`, which exposes before-step and after-step actions to
solvers.

## Contract

`create_absorption_strategy` calls
`StrategyClass(grid, boundary_config, physics)`. Subclass
`AbsorptionStrategy`. Its abstract constructor declaration takes no
arguments, but the factory passes those three objects.

| Name and signature | Caller and timing | Return or state | Status |
| --- | --- | --- | --- |
| `__init__(grid, boundary_config, physics)` | Factory, once | Store profile and parameters | Required |
| `set_time_step(dt)` | `BoundaryCondition`, after construction | Store `dt` if per-step damping needs it | Optional override |
| `get_potential_distribution()` | Controller setup, once | Scalar, `grid.shape`, or `(batch, 1, *grid.shape)` potential term | Abstract |
| `apply_absorption(psi)` | Solver after a step | Updated real-space field with trailing `grid.shape` | Abstract |
| `density_loss_rate()` | Controller noise setup, once | Array of shape `grid.shape` in ps⁻¹, or `None` | Optional override |
| `after_step_is_noop` | Solver optimization and adaptive-step validation | True only if `apply_absorption` leaves `psi` unchanged | Optional class attribute |
| `uses_standard_profile` | Configuration validation | True if the strategy uses `create_absorption_profile` and requires `sin2` or `parabolic` | Optional class attribute |
| `uses_batched_hbar` and `set_batch_hbar(hbar)` | `BoundaryCondition` setup when hbar varies by member | Rebuild a potential with hbar shaped `(batch, 1, 1[, 1])` | Optional capability and method |

`create_absorption_profile(grid.shape, boundary_config)` builds a configured
edge ramp. In 2D it takes the maximum of the x and y ramps, so corners have
weight 1, not the sum of two edges. An axis of size 1 contributes zero. The
width on an axis of `n` cells is `min(n // 2, max(1, int(n * fraction)))`
when the fraction is positive; zero fraction gives zero width. A strategy
can use that helper or construct another profile. Set `uses_standard_profile`
when using the helper so config validation checks its supported profile types.
Built-in CAP and mask strategies return `strength * profile` from
`density_loss_rate()`. The default returns `None`; override it when a plugin
absorber has a known density loss rate and needs matched Wigner vacuum noise.

## Step-by-step

1. Create `polarism_plugins/absorption/soft_edge.py` and register a name.
2. In `__init__`, compute a profile with grid shape and save the configured
   strength. Use `compute_engine.xp` for backend operations.
3. Store `dt` in `set_time_step`; `BoundaryCondition` calls it before the
   simulation runs.
4. Return zero from `get_potential_distribution` for a pure after-step mask.
   Implement `apply_absorption` to multiply the completed `psi` by the mask.
5. Select `cfg.boundary_condition.absorption` and compare edge and center
   values in a small test.

## Complete example

```python
--8<-- "examples/plugins/polarism_plugins/absorption/soft_edge.py"
```

`create_absorption_profile` supplies edge weights. The example returns zero
potential, then applies `exp(-strength * dt * profile / 2)` after each step.
It sets `after_step_is_noop = False` because that multiplication changes the
field. The `physics_constants` argument is accepted because the factory
passes it, though this particular mask does not use it.

## GPU and performance notes

The profile and mask calculation use `compute_engine.xp`, so they remain on
CuPy for GPU runs. Both `rk4-cuda` and `split-step-fft-cuda` require an
after-step no-op for optimized chunks and CUDA graphs. A mask like this takes
their regular stepping path. For a CAP-style strategy, return the complex
potential in `get_potential_distribution`, leave `psi` unchanged in
`apply_absorption`, and then set `after_step_is_noop = True`. Adaptive
stepping also requires a no-op after-step action. When multiplying a mask,
cast it to `psi.real.dtype` to preserve a complex64 field's dtype; retain
the original high-precision mask if the strategy can see multiple dtypes.

A CAP plugin whose potential depends on `physics.hbar` should declare
`uses_batched_hbar = True` and implement `set_batch_hbar(hbar)`. The method
rebuilds its potential using the supplied member-specific hbar array;
`BoundaryCondition` calls it when a sweep varies `physics.hbar`. The built-in
CAP does this, keeping the density decay rate independent of each member's
hbar. A CAP subclass that changes the potential formula should override the
method too.

## Supported by solvers

| Solver family | Plugin strategy behavior |
| --- | --- |
| `rk4-fdm`, `rk4-fdm-fused`, `split-step-fft`, `etd-rk2`, `ip-rk4`, `ifrk-fft-cuda`, `ifrk4-fft-cuda` | Use the combined potential and after-step action |
| `rk4-cuda`, `split-step-fft-cuda` | Accept the strategy; post-step actions disable their optimized chunk path |

## Pitfalls

- Do not apply the same damping in both the potential and mask paths unless
  that double action is intentional.
- `after_step_is_noop=True` must reflect `apply_absorption` behavior, not just
  the absence of a Python exception.
- A post-step mask is a separate operation after the integrator's stages.

## Testing

From the repository root, run this short CPU check after importing the example plugins:

```python
import numpy as np
import polarism as ps

ps.load_plugins("examples/plugins")
cfg = ps.Config()
cfg.grid.nx = cfg.grid.ny = 8
cfg.grid.lx = cfg.grid.ly = 16.0
cfg.solver.dt = 0.001
cfg.solver.total_time = 0.002
cfg.boundary_condition.absorption = "example-soft-edge"
run = ps.SimulationController(cfg)
field = np.ones(run.grid.shape, dtype=np.complex64)
damped = run.boundary_condition.after_step_action(field)
assert np.abs(damped).max() <= 1.0
assert damped.dtype == field.dtype
```

The integration suite additionally runs two complete steps with this strategy.
