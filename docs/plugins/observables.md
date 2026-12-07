# Observable and visitor plugins

Register a factory with `polarism.results.register_observable(name)` and select
it with `cfg.result.observables = (name,)`. Factories receive the initialized
`SimulationController` and return one `ResultNode` or a list of nodes. Unknown
names fail configuration validation and list registered observables. The
registry already holds the
[built-in observables](../user-guide/output-and-results.md);
a plugin name that equals one of them raises a registration error, and two
selected observables must not produce nodes with the same name.

`ResultNode.compute_fn(**context)` receives `state`, `grid`, `P_total`, and
`scalar_groups`, the context keys passed by
`SimulationController._record_results`. Use `compute_engine.xp` for NumPy or
CuPy operations. For `is_field=False`, storage records the value returned by
`compute_fn`; `reduce_dim_fn` is evaluated when a CPU visitor requests the node, including live
view. A device-only visitor can skip this reduction. Return a 0-D backend array for a scalar to avoid a GPU sync during
result computation. Set `save` and `expose` to control storage and live view.

`ResultNode(name, compute_fn, reduce_dim_fn, cmap, clim, expose, save,
is_field=None, static=False, label=None, units=None)` defines the saved
observable. `cmap` and `clim` control field display; `label` and `units`
describe saved data. `static=True` saves a field once. When `is_field` is
omitted, it defaults to whether `cmap` is set. Pass `is_field=True` explicitly
for a spatial field without a colormap. Scalar nodes in a batch return one
value per member; fields retain the member axis.

```python
--8<-- "examples/plugins/polarism_plugins/observable/center_of_mass.py"
```

The example computes a circular density mean in µm, so a wave packet crossing
the periodic x seam remains near that seam. An empty or uniform field returns
zero. It reads the current wavefunction and grid coordinates without
transferring arrays to the host.

For a custom consumer, subclass `ResultVisitor` and call
`controller.add_visitor(visitor)` before `controller.run()`. Nodes are built
when the first visitor is added, even when no configured output is enabled.
`needs(nodes)` returns the set of node names to compute; `visit_all(nodes,
t=..., cached=..., **context)` receives each sampled frame. `cached` maps
node names to `(field, reduced)` pairs. Set `data_location` to `"cpu"` or
`"device"` to choose host or backend arrays. `fatal_on_error` controls whether
a visit error or a failure in an observable needed only by optional visitors
stops the run. Required storage dependencies remain fatal. An optional
`finalize()` is called at the end of
the run, including after an exception. Custom visitors and storage sample at
`result.save_every` and include the initial state and any stop tick. Live view
refreshes and animation frames do not add storage samples.

## Accumulator plugins

Register an `Accumulator` subclass with
`polarism.results.register_accumulator("name")` and select it in
`cfg.result.accumulators = {"name": {"start": 0.0, "every": 1.0}}`.
The class constructor receives the initialized controller and the common
`start`, `stop`, and `every` parameters. Declare additional accepted keys in
`parameter_keys`; unknown keys fail config validation. Implement `update(state,
t)` using `compute_engine.xp` device operations without host reads or syncs.
Keep raw sums in float64 or complex128 arrays. `state_dict()` returns those
arrays together with base sampling metadata; `load_state_dict(values)` restores
them for checkpoint resume. `results()` returns `AccumulatedResult` instances
with `name`, `value`, `dims`, `units`, `label`, `wigner_corrected`, and
`linear`. Set `linear=True` for values that can be averaged across sweep
members; `SweepResults.mean` also checks matching energy axes for spectra.
Include a leading `member` dimension in batched runs. The base class exposes
`ndim` (spatial rank), `shape` and `dims` (public observable shape and axes),
`cell` (cell length or area), `cells` (spatial cell count), `delta` (broadcast
Wigner vacuum density correction), `strength` (broadcast noise strength), and
`wigner_corrected` (whether Wigner correction applies). It also tracks
`samples`, `t_first`, and `t_last`; call `_sampled(t)` once per update.
Finalized results are written at the end of the run and exposed through
`controller.accumulated`.
