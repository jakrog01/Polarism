# Storage format plugins

Register a `BaseStorage` subclass with `polarism.results.register_storage`.
Select it with `cfg.result.formats = ("example-scalar-csv",)`. The tuple is
combined with the built-in `save_hdf5`, `save_npy`, and `save_json` flags;
each selected name is constructed once. Unknown names fail configuration
validation and list the registered formats. The built-in names are `hdf5`,
`npy`, and `json`.

The constructor contract is `StorageClass(output_dir, batch_size, config, x, y, context)`.
`output_dir` is the run's `Path`; `config` is the full `Config`; `x` and `y`
are host coordinate arrays (`y=None` for a 1D grid). `context` is a frozen `StorageContext` with the
member count, member indices and seeds, and resume state and time. Subclass
`BaseStorage` and implement `dump_batch`, `write_static`, and `finalize`.
`write_accumulated(results, metadata)` and `set_step_statistics(statistics)`
have no-op defaults; override them to save finalized accumulator values and
adaptive step counts. `set_stop_times(stop_times)` also has a no-op default.
Its `add_to_batch(t, nodes, **context)` buffers
saved fields and scalars and calls `dump_batch` at the configured batch size.
`node_metadata` holds each saved node's label and optional units. Built-in
formats add `dims` and `units` metadata; plugins can use
`dataset_metadata(name, static=False, field=False)` for the same mapping. Override
`add_to_batch` if a format supports only some node types.

`dump_batch()` writes buffered frames and clears the buffers. `write_static(name,
field)` saves a time-independent field; `finalize()` writes remaining frames
and closes resources. `flush()` writes pending frames while keeping storage
open, for checkpoints. `write_accumulated` receives a name-to-result mapping
and a name-to-sampling-metadata mapping; each result supplies `value`, `dims`,
`units`, `label`, `wigner_corrected`, and `linear`. The default methods permit
formats that do not support these optional data types.

`add_to_batch`, `dump_batch`, and `write_static` run on the background writer
thread during frame output. Construction, `flush`, `set_stop_times`,
`set_step_statistics`, `write_accumulated`, and `finalize` run on the simulation
thread after queued writes drain. `cached` values and
`scalar_groups` passed to `add_to_batch` are host NumPy arrays, including
0-D arrays for scalars. Flush the final batch in `finalize`. Storage errors
propagate to the simulation thread.

On resume, the framework trims saved frames after `context.resume_time` for
the built-in HDF5, NPY, and JSON formats. A plugin format must trim its own
output before appending, and use `context.resume` to reopen existing files.

```python
--8<-- "examples/plugins/polarism_plugins/storage/scalar_csv.py"
```

This small example writes only saved scalar nodes, including built-in `norm`,
to `scalars.csv`. On resume it keeps rows through the checkpoint time, restores
the existing column order, and appends without another header. The [integration test](https://github.com/jakrog01/Polarism/blob/master/tests/integration/test_example_plugins.py)
loads it through plugin discovery and checks the output.
