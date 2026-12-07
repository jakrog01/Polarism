# Grid plugins

## When to write one

Write a grid plugin to supply different coordinates or grid metadata while keeping one of Polarism's supported boundary semantics. Subclass a built-in grid when its coordinates and Fourier frequencies suit your model.

## Contract

`create_grid` calls `GridClass(grid_config)`. The `SimulationGrid` protocol describes the shared spatial attributes.

| Name | Meaning |
| --- | --- |
| `boundary` class attribute | `"periodic"` or `"closed-interval"`; checked by `register_grid` and solver compatibility |
| `ndim` | Spatial dimension, 1 or 2 |
| `shape` | Spatial array shape: `(nx,)` or `(ny, nx)` |
| `spacing`, `lengths` | Tuples in the same axis order as `shape`: `(dx,)` or `(dy, dx)`, `(lx,)` or `(ly, lx)` |
| `nx`, `lx`, `dx`, `X`, `kx`, `KX` | x-axis size, length, spacing, coordinates, frequencies, and spectral coordinates |
| `grid_type`, `k_squared` | Configured registry identifier and squared FFT frequency field of shape `grid.shape` |
| `ny`, `ly`, `dy`, `Y`, `ky`, `KY` | Required only for 2D grids; absent from 1D grids |

`X`, `KX`, and `k_squared` use shape `grid.shape`. In 2D, `X`, `Y`, `KX`, and `KY` use `(ny, nx)`. A 1D plugin should leave y-axis attributes undefined so accidental 2D assumptions fail clearly.

The decorator rejects classes without a valid `boundary`. Solver compatibility uses that class attribute rather than the registration name. `GridParameters.extra` can carry setup values.

Built-in grid constructors copy `cfg.grid_type`, so subclasses keep their registered name. On a closed-interval grid, FFT frequencies use the node spacing and imply a period of `n × spacing`, which differs from the interval length. They are not closed-interval spectral eigenvalues.

## Step-by-step

1. Create `polarism_plugins/grid/labelled_periodic.py`.
2. Subclass `PeriodicGrid` and register a distinct name.
3. Call the base constructor to fill coordinates and frequencies, then read custom metadata from `cfg.extra`.
4. Set `cfg.grid.grid_type = "example-labelled-periodic"` and construct a controller. Check `grid.shape` and `grid.spacing` before running.

## Complete example

```python
--8<-- "examples/plugins/polarism_plugins/grid/labelled_periodic.py"
```

The inherited constructor supports both dimensions. The class declares periodic boundary semantics, retains its registered grid type, and validates a nonempty `label` from `GridParameters.extra`.

## GPU and performance notes

The built-in base uses `compute_engine.xp`, so inherited arrays are NumPy on CPU or CuPy on an active GPU. A from-scratch grid should follow that rule and avoid moving coordinate arrays to the host during solver setup.

## Supported by solvers

| Boundary value | Built-in methods accepted by compatibility checks |
| --- | --- |
| `periodic` | All built-in methods |
| `closed-interval` | `rk4-fdm`, `rk4-fdm-fused`, `rk4-cuda` |

All built-in methods support `ndim` 1 and 2. The compatibility check treats a plugin solver without an `ndim` capability as 2D-only.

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
cfg.grid.ndim = 1
cfg.grid.grid_type = "example-labelled-periodic"
cfg.grid.extra = {"label": "trial"}
run = ps.SimulationController(cfg)
assert run.grid.label == "trial"
assert run.grid.X.shape == run.grid.shape == (cfg.grid.nx,)
assert not hasattr(run.grid, "Y")
```
