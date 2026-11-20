# Storage format plugins

Register a `BaseStorage` subclass with `polarism.results.storage.register_storage`.
Select it with `cfg.result.formats = ("example-scalar-csv",)`. The tuple is
combined with the built-in `save_hdf5`, `save_npy`, and `save_json` flags;
each selected name is constructed once. Unknown names fail configuration
validation and list the registered formats. The built-in names are `hdf5`,
`npy`, and `json`.

The constructor contract is `StorageClass(output_dir, batch_size, config, x, y, context)`.
`output_dir` is the run's `Path`; `config` is the full `Config`; `x` and `y`
are host coordinate arrays. `context` is a frozen `StorageContext` with the
member count, member indices and seeds, and resume state and time. Subclass
`BaseStorage` and implement `dump_batch`,
`write_static`, and `finalize`. Its `add_to_batch(t, nodes, **context)` buffers
saved fields and scalars and calls `dump_batch` at the configured batch size.
`node_metadata` holds each saved node's label and optional units. Built-in
formats add `dims` and `units` metadata; plugins can use
`dataset_metadata(name, static=False, field=False)` for the same mapping. Override
`add_to_batch` if a format supports only some node types.

Per-frame storage methods run on the background writer thread; construction
and `finalize` run on the simulation thread. `cached` values and
`scalar_groups` passed to `add_to_batch` are host NumPy arrays, including
0-D arrays for scalars. Flush the final batch in `finalize`. Storage errors
propagate to the simulation thread.

```python
--8<-- "examples/plugins/polarism_plugins/storage/scalar_csv.py"
```

This small example writes only saved scalar nodes, including built-in `norm`,
to `scalars.csv`. On resume it keeps rows through the checkpoint time, restores
the existing column order, and appends without another header. The [integration test](index.md)
loads it through plugin discovery and checks the output.
