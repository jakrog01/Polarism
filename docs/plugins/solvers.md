# Solver plugins

A solver integrates the condensate and reservoir fields. The controller builds a
[`Model`](../plugins/index.md) containing the grid, batched physics,
potential, pump, reservoir, boundary condition, and optional stochastic noise.
A plugin receives this model at construction and for every step.

## Contract

```python
from polarism.solver import AbstractSolver, ACCEPTED, SolverCapabilities, register_solver

POLARISM_PLUGIN_API = 2

@register_solver("my-solver")
class MySolver(AbstractSolver):
    capabilities = SolverCapabilities(ndim={1, 2}, kinetic_relaxation=True,
                                      description="Example solver")

    def step(self, model, state, dt=None):
        dt = self.fixed_step_dt(dt)
        rate, reservoir_rates = model.rhs(
            state.field, model.reservoir.get_state(), state.t
        )
        state.field = model.boundary.after_step_action(state.field + dt * rate)
        model.reservoir.set_state(tuple(
            field + dt * derivative
            for field, derivative in zip(model.reservoir.get_state(), reservoir_rates)
        ))
        state.step += 1
        state.t = state.t0 + state.step * dt
        return ACCEPTED
```

`AbstractSolver.__init__(config, grid, model)` sets `self.config`,
`self.physics`, `self.batch_physics`, and `self.xp`. The factory always calls
`SolverClass(config, grid, model)`. `model.physics` is `BatchPhysics`, whose
`get(name)` returns a scalar or an array broadcast across batch members.

`step(model, state, dt=None)` returns a frozen `StepReport`. Fixed-step solvers
must call `self.fixed_step_dt(dt)` before touching the state or reservoir. It
returns `config.solver.dt` for `None` or an equal value, and raises `ValueError`
for any other value. Fixed-step solvers return
the shared `ACCEPTED` object. An accepted step updates `state.step` and sets
`state.t = state.t0 + state.step * dt`; this keeps stage times stable through
chunked runs and checkpoint resume. `state.field` and reservoir fields use
`(B, C, *S)` arrays, with `C` equal to 1 or 2 and `S=(nx,)` or `(ny, nx)`. Assigning `state.field`
invalidates its spectral cache.

Adaptive solvers declare `capabilities.adaptive=True` and provide an embedded
tableau. In adaptive mode, `step(model, state, h)` is a trial: it commits the
field, spectral field, reservoir, and `state.t += h` only when the normalized
error is at most one. It leaves `state.step` unchanged. A rejected trial leaves
the state untouched. Return `StepReport(accepted, error, dt_next)`, with a
finite normalized error and optionally a proposed next trial size. When
`dt_next` is `None`, the inherited `advance` uses its PI controller. The
driver counts schedule ticks and sets the final tick time. Adaptive solvers
must route `advance` through that driver.

An overflowing IFRK adaptive trial reports a finite rejection error of
`1e300` and leaves the state unchanged. The controller clamps the next trial
factor to its minimum for this value.

The inherited `advance(model, state, n_steps)` calls `step` and applies
`model.noise` after each accepted step unless the solver sets
`injects_noise = True`. That flag means `step` or an overridden `advance`
inserts noise at the solver's defined point within every completed step.
An override owns the time and step updates. Pump samples come from
`model.pump(t)` at the method's stage times.

`model.rhs(field, reservoir_fields, t, out=None)` is the finite difference
reference derivative. It includes the configured potential, interactions,
reservoir blueshifts and gain, decay, kinetic relaxation, coherent drive and its
rotating-frame energy, configured extra [terms](terms.md), and reservoir rates.
For spinors it also includes opposite-spin interactions, Zeeman splitting, and
TE–TM coupling. A simple plugin can use it directly. A solver with fused kernels can
read model components and use its own stage implementation.

CUDA solver device caches may retain converted potential and pump arrays by
object identity across `advance` calls. Replace the model's potential or pump
array object to change its values; do not modify those arrays in place between
calls.

## Capabilities

The controller checks `SolverClass.capabilities` during validation. The frozen
`SolverCapabilities` fields describe component counts, dimensions, grid
boundaries, built-in reservoirs, plugin reservoir support, potential, kinetic
relaxation, dispersion, stochastic noise, adaptive stepping, coherent drive,
time-dependent potential, CUDA optimization, quantitative reservoir support,
and a description. Every field has a
conservative default (one component, 2D, periodic grid, all built-in
reservoirs through the generic interface, parabolic dispersion, both noise
modes, no kinetic relaxation, no coherent drive, and no time-dependent
potential), so declare only what differs. Set-valued fields accept plain sets
but reject bare strings. Declare only modes that your solver actually
implements. A plugin with no declaration receives a
warning and conservative defaults: one component, 2D periodic grid, generic
reservoir interface, parabolic dispersion, no kinetic relaxation.

`cuda` (default `False`) marks an optimized CUDA solver and controls GPU selection warnings. `time_dependent_potential` (default `False`) declares support for a nonconstant potential envelope. `terms` (default `True`) says whether the solver adds the [extra
terms](terms.md) from `cfg.terms`; a solver that integrates with `model.rhs`
gets them automatically, and a solver with its own kernels declares
`terms=False` until it implements them. `dispersion` lists the
[dispersion](dispersion.md) names the solver accepts, or `{"*"}` when it builds
its kinetic propagator from `model.dispersion.energy(grid, model.physics)` for
scalar fields and `model.dispersion.matrix(grid, model.physics, 2)` for spinor
fields, for every registered kind. Validation rejects a configuration outside either
declaration.

`custom_reservoirs` is `"quantitative"`, `"diagnostic"`, or `"unsupported"`.
The `quantitative_reservoirs` set identifies built-in reservoirs appropriate
for quantitative coupling comparisons. `rk4-fdm-fused` rejects
`reservoir_type: none`; the other built-in solvers support it.

## Midpoint example

```python
--8<-- "examples/plugins/polarism_plugins/solver/midpoint_fdm.py"
```

The example evaluates `model.rhs` at the start and midpoint and updates the
condensate and reservoir together. Compare it with `rk4-fdm` using a small
step size when changing the model or solver.
