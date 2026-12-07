"""Read saved HDF5, NumPy, and JSON simulation results."""
from __future__ import annotations

import json
from copy import deepcopy
from collections.abc import Mapping
from pathlib import Path

import h5py
import numpy as np


class _LazyDatasets(Mapping):
    """Expose HDF5 datasets by name; slice them to read only part of a file."""

    def __init__(self, group, *, field=False):
        self._group = group
        self._field = field
        self._names = {name: name for name in group} if group is not None else {}

    def __getitem__(self, name):
        dataset = self._group[self._names[name]]
        if self._field and "component" in dataset.attrs.get("dims", ()):
            axis = tuple(dataset.attrs["dims"]).index("component")
            return _ScalarComponentDataset(dataset) if dataset.shape[axis] == 1 else dataset
        return dataset

    def __iter__(self):
        return iter(self._names)

    def __len__(self):
        return len(self._names)


class Results:
    """Saved arrays and metadata, with an optional open HDF5 handle.

    Attributes
    ----------
    time : ndarray
        Saved frame times in ps, shape (frame,).
    fields : mapping
        Named field arrays or lazy datasets; frames precede spatial axes.
    scalars : mapping
        Named scalar traces or lazy datasets, indexed by frame.
    scalar_groups : mapping
        Named groups of labeled scalar traces.
    static : mapping
        Time-independent arrays keyed by result name.
    config : mapping
        Serialized simulation configuration for this result.
    x : ndarray or None
        X-grid coordinates in µm, shape (nx,).
    y : ndarray or None
        Y-grid coordinates in µm for two-dimensional runs.
    attrs : mapping
        Storage metadata such as format version and grid dimensionality.
    accumulated : mapping
        Final accumulated arrays or lazy datasets keyed by observable name.
    accumulated_meta : mapping
        Accumulated axis names, units, sample counts, and linearity flags."""

    def __init__(self, time, fields, scalars, scalar_groups, static, config, x, y, attrs,
                 handle=None, accumulated=None, accumulated_meta=None):
        """Initialize public state and configure result processing.

        Parameters
        ----------
        time : ndarray
            Saved frame times in ps, shape (frame,).
        fields : mapping
            field arrays, keyed by observable name; shapes include spatial axes.
        scalars : mapping
            scalar values or saved scalar arrays keyed by name.
        scalar_groups : mapping
            groups of labeled scalar values or arrays.
        static : mapping
            Time-independent arrays keyed by result name.
        config : mapping
            serialized simulation configuration.
        x : array or None
            x-grid coordinates in µm.
        y : array or None
            y-grid coordinates in µm for two-dimensional runs.
        attrs : mapping
            file metadata including grid dimensionality.
        handle : h5py.File or None
            open file owning lazy datasets; default None.
        accumulated : mapping or None
            finalized accumulated arrays keyed by name.
        accumulated_meta : mapping or None
            dimensions, units, and sample counts for accumulated arrays."""
        self.time = time
        self.fields = fields
        self.scalars = scalars
        self.scalar_groups = scalar_groups
        self.static = static
        self.config = config
        self.x = x
        self.y = y
        self.attrs = attrs
        self.accumulated = accumulated if accumulated is not None else {}
        self.accumulated_meta = accumulated_meta if accumulated_meta is not None else {}
        self._handle = handle

    @property
    def kx(self):
        """FFT-shifted angular x wavenumbers in inverse micrometres.

        Returns
        -------
        ndarray or None; FFT-shifted x angular wavenumbers in µm^-1."""
        if self.x is not None and len(self.x) > 1:
            size, spacing = len(self.x), self.x[1] - self.x[0]
        else:
            grid = self.config.get("grid", {})
            size = grid.get("nx")
            if size is None:
                return None
            spacing = grid["lx"] / (size if grid.get("grid_type") == "periodic" else max(size - 1, 1))
        return 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(size, spacing))

    @property
    def ky(self):
        """FFT-shifted angular y wavenumbers in inverse micrometres.

        Returns
        -------
        ndarray or None; FFT-shifted y angular wavenumbers in µm^-1."""
        if self.y is not None and len(self.y) > 1:
            size, spacing = len(self.y), self.y[1] - self.y[0]
        else:
            grid = self.config.get("grid", {})
            if grid.get("ndim") == 1:
                return None
            size = grid.get("ny")
            if size is None:
                return None
            spacing = grid["ly"] / (size if grid.get("grid_type") == "periodic" else max(size - 1, 1))
        return 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(size, spacing))

    def close(self):
        """Close an open HDF5 file."""
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class _ScalarComponentDataset:
    """Expose a canonical scalar field in its public shape without copying."""

    def __init__(self, dataset):
        self.dataset = dataset
        self.attrs = dataset.attrs
        self.dtype = dataset.dtype
        self._component_axis = 2 if "member" in dataset.attrs["dims"] else 1
        self.shape = tuple(size for axis, size in enumerate(dataset.shape)
                           if axis != self._component_axis)
        self.ndim = len(self.shape)

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        key = list(key)
        if Ellipsis in key:
            index = key.index(Ellipsis)
            key[index:index + 1] = [slice(None)] * (self.ndim - len(key) + 1)
        key += [slice(None)] * (self._component_axis - len(key))
        key.insert(self._component_axis, 0)
        return self.dataset[tuple(key)]

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self[:], dtype=dtype)

    def __len__(self):
        return self.shape[0]

    @property
    def size(self):
        return int(np.prod(self.shape))


def _expand_key(key, ndim):
    if not isinstance(key, tuple):
        key = (key,)
    parts = list(key)
    ellipses = [index for index, part in enumerate(parts) if part is Ellipsis]
    if len(ellipses) > 1:
        raise IndexError("an index can only have a single ellipsis")
    if ellipses:
        index = ellipses[0]
        parts[index:index + 1] = [slice(None)] * (ndim - len(parts) + 1)
    if len(parts) > ndim:
        raise IndexError("too many indices for result dataset")
    return tuple(parts + [slice(None)] * (ndim - len(parts)))


class _MemberDataset:
    """Read one member's frames from its batch dataset."""

    def __init__(self, dataset, position, static=False, dims=()):
        self.dataset = dataset
        self.position = position
        self.static = static
        self._static_member = static and "member" in dims
        self.shape = dataset.shape[1:] if self._static_member else (
            dataset.shape if static else (dataset.shape[0], *dataset.shape[2:])
        )
        self.dtype = dataset.dtype
        self.attrs = getattr(dataset, "attrs", {})

    def __getitem__(self, key):
        if self.static:
            key = _expand_key(key, len(self.shape))
            return self.dataset[(self.position, *key)] if self._static_member else self.dataset[key]
        key = _expand_key(key, len(self.shape))
        return self.dataset[(key[0], self.position, *key[1:])]

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self[:], dtype=dtype)

    def __len__(self):
        return self.shape[0]

    @property
    def size(self):
        return int(np.prod(self.shape))


class _SweepDataset:
    """Concatenate member slices only when requested by the caller."""

    def __init__(self, datasets, locations):
        self.datasets = datasets
        self.locations = locations
        first = datasets[0]
        if any(dataset.shape[0] != first.shape[0] or dataset.shape[2:] != first.shape[2:]
               for dataset in datasets[1:]):
            raise ValueError("Sweep batches have incompatible frame or grid shapes")
        self.shape = (first.shape[0], len(locations), *first.shape[2:])
        self.dtype = first.dtype
        self.attrs = getattr(first, "attrs", {})

    def __getitem__(self, key):
        key = _expand_key(key, len(self.shape))
        frame = key[0]
        member_key = key[1] if len(key) > 1 else slice(None)
        spatial = key[2:]
        positions = np.arange(len(self.locations))[member_key]
        if np.isscalar(positions):
            batch, local = self.locations[int(positions)]
            return self.datasets[batch][(frame, local, *spatial)]
        values = [self.datasets[batch][(frame, local, *spatial)]
                  for batch, local in (self.locations[int(i)] for i in positions)]
        axis = 0 if isinstance(frame, (int, np.integer)) else 1
        if not values:
            sample = np.asarray(self.datasets[0][(frame, 0, *spatial)])
            shape = list(sample.shape)
            shape.insert(axis, 0)
            return np.empty(shape, dtype=self.dtype)
        return np.stack(values, axis=axis)

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self[:], dtype=dtype)

    def __len__(self):
        return self.shape[0]

    @property
    def size(self):
        return int(np.prod(self.shape))


class _SweepMapping(Mapping):
    """Map names to lazy datasets spanning all sweep batches."""

    def __init__(self, results, locations, attribute):
        self.results = results
        self.locations = locations
        self.attribute = attribute

    def __getitem__(self, name):
        return _SweepDataset([getattr(result, self.attribute)[name] for result in self.results],
                             self.locations)

    def __iter__(self):
        return iter(getattr(self.results[0], self.attribute))

    def __len__(self):
        return len(getattr(self.results[0], self.attribute))


class SweepResults:
    """Read a sweep manifest and provide lazy member and combined result views.

    Attributes
    ----------
    path : pathlib.Path
        Sweep directory containing the manifest and batch results.
    manifest : mapping
        Decoded sweep.json manifest.
    parameters : list[dict]
        Parameter overrides for each global sweep member.
    parameter_table : dict[str, ndarray]
        One vector of parameter values per sweep parameter key.
    fields : mapping
        Named field arrays or lazy datasets; frames precede spatial axes.
    scalars : mapping
        Named scalar traces or lazy datasets, indexed by frame."""

    def __init__(self, path: Path):
        """Initialize public state and configure result processing.

        Parameters
        ----------
        path : pathlib.Path
            Sweep directory containing ``sweep.json``."""
        self.path = path
        self.manifest = json.loads((path / "sweep.json").read_text())
        self.parameters = self.manifest["parameters"]
        self.parameter_table = {key: np.asarray([row[key] for row in self.parameters])
                                for key in self.manifest["parameter_keys"]}
        self._results = []
        try:
            for i in range(len(self.manifest["batches"])):
                self._results.append(load_results(path / f"batch_{i:03d}"))
        except BaseException:
            self.close()
            raise
        self._locations = [(entry["batch"], entry["position"])
                           for entry in self.manifest["members"]]
        self.fields = _SweepMapping(self._results, self._locations, "fields")
        self.scalars = _SweepMapping(self._results, self._locations, "scalars")

    def __len__(self):
        return len(self.parameters)

    def __iter__(self):
        return (self.member(i) for i in range(len(self)))

    def member(self, index: int) -> Results:
        """Return a Results-compatible view of one global member index.

        Parameters
        ----------
        index : int
            int; zero-based sweep member position.

        Returns
        -------
        Results
            lazy view of one sweep member without a member axis."""
        batch, position = self._locations[index]
        result = self._results[batch]
        config = deepcopy(result.config)
        for path, value in self.parameters[index].items():
            if path.startswith("lasers["):
                entry, field = path.split("].", 1)
                config["laser"].setdefault("entry_overrides", {}).setdefault(str(int(entry[7:])), {})[field] = value
                continue
            parts = path.split(".")
            target = config
            for part in parts[:-1]:
                target = target[part]
            target[parts[-1]] = value
        def select(mapping, section, static=False):
            return {
                name: _MemberDataset(value, position, static=static,
                                     dims=getattr(value, "attrs", {}).get("dims", result.attrs.get("datasets", {}).get(f"{section}/{name}", {}).get("dims", ())))
                for name, value in mapping.items()
            }
        accumulated = {
            name: (_MemberDataset(value, position, static=True,
                                  dims=result.accumulated_meta[name]["dims"])
                   if "member" in result.accumulated_meta[name]["dims"] else value)
            for name, value in result.accumulated.items()
        }
        return Results(result.time, select(result.fields, "fields"), select(result.scalars, "scalars"),
                       {name: select(group, f"scalar_groups/{name}") for name, group in result.scalar_groups.items()},
                       select(result.static, "static", static=True), config, result.x, result.y,
                       {**result.attrs, "member_index": index,
                        **({"stop_time": float(result.attrs["stop_time"][position])}
                           if "stop_time" in result.attrs else {}),
                        "parameters": self.parameters[index]},
                       accumulated=accumulated, accumulated_meta=result.accumulated_meta)

    def mean(self, name: str, members=None):
        """Return the sample-weighted mean of a linear accumulated result.

        Spectra require identical energy coordinates for every selected member.

        Parameters
        ----------
        name : str
            str; registry key or result name.
        members : iterable of int or None
            selected sweep members; None selects all.

        Returns
        -------
        ndarray
            sample-count-weighted mean in the accumulated result units.

        Raises
        ------
        ValueError
            When the requested result is unavailable or its arguments are invalid."""
        if not self._results[0].accumulated_meta.get(name, {}).get("linear", False):
            raise ValueError(f"{name!r} is not a linear accumulated result")
        selected = range(len(self)) if members is None else members
        numerator = None
        total = 0
        reference_energy = None
        for index in selected:
            result = self.member(index)
            if name in ("spectrum_k", "spectrum_x"):
                energy_name = f"{name}_energy"
                try:
                    energy = np.asarray(result.accumulated[energy_name])
                except KeyError as exc:
                    raise ValueError(f"{name!r} requires saved {energy_name!r} coordinates for averaging") from exc
                if reference_energy is None:
                    reference_energy = energy
                elif not np.array_equal(energy, reference_energy):
                    raise ValueError(f"{name!r} cannot be averaged: selected members have different energy axes")
            count = int(result.accumulated_meta[name]["samples"])
            value = np.asarray(result.accumulated[name])
            numerator = value * count if numerator is None else numerator + value * count
            total += count
        if total == 0:
            raise ValueError("members must contain at least one sampled member")
        return numerator / total

    def close(self):
        """Close every underlying batch result file."""
        for result in self._results:
            result.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def _load_hdf5(path: Path) -> Results:
    handle = h5py.File(path, "r")
    try:
        attrs = dict(handle.attrs)
        version = attrs.get("format_version")
        if version != 3:
            raise ValueError(f"results format v{version} is not supported by this Polarism version; supported: 3")
        config = json.loads(handle["config"].attrs["json"]) if "config" in handle else {}
        grid = handle.get("grid")
        x = grid["x"][:] if grid is not None and "x" in grid else None
        y = grid["y"][:] if grid is not None and "y" in grid else None
        groups = handle.get("scalar_groups")
        scalar_groups = {name: _LazyDatasets(group) for name, group in groups.items()} if groups else {}
        accumulated_group = handle.get("accumulated")
        accumulated = {name: group["value"] for name, group in accumulated_group.items()} if accumulated_group else {}
        accumulated_meta = {
            name: {**dict(group.attrs), **dict(group["value"].attrs)}
            for name, group in accumulated_group.items()
        } if accumulated_group else {}
        return Results(
            handle["time"][:], _LazyDatasets(handle.get("fields"), field=True),
            _LazyDatasets(handle.get("scalars")), scalar_groups,
            _LazyDatasets(handle.get("static")), config, x, y, attrs, handle,
            accumulated, accumulated_meta,
        )
    except BaseException:
        handle.close()
        raise


def _empty_records(metadata):
    grid = metadata.get("config", {}).get("grid", {})
    lengths = {"time": 0, "member": metadata.get("members", 0),
               "component": 2 if metadata.get("config", {}).get("physics", {}).get("spin") == "spinor" else 1,
               "stokes": 4, "x": grid.get("nx", 0), "y": grid.get("ny", 0)}
    lengths["kx"] = lengths["x"]
    lengths["ky"] = lengths["y"]
    sections = {"fields": {}, "scalars": {}, "scalar_groups": {}}
    for path, attributes in metadata.get("datasets", {}).items():
        section, separator, name = path.partition("/")
        if not separator or section not in sections:
            continue
        shape = tuple(lengths.get(axis, 0) for axis in attributes.get("dims", ()))
        value = np.empty(shape, dtype=complex if name == "psi" else float)
        if section == "scalar_groups":
            group, _, label = name.partition("/")
            sections[section].setdefault(group, {})[label] = value
        else:
            sections[section][name] = value
    return sections


def _load_npy(path: Path) -> Results:
    metadata_path = path / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing result metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text())
    version = metadata.get("format_version")
    if version != 3:
        raise ValueError(f"results format v{version} is not supported by this Polarism version; supported: 3")
    batches = sorted(path.glob("batch_*.npz"))
    arrays = {}
    for batch in batches:
        with np.load(batch) as data:
            for name in data.files:
                arrays.setdefault(name, []).append(data[name])
    combined = {name: np.concatenate(parts, axis=0) for name, parts in arrays.items()}
    combined.setdefault("time", np.empty(0))
    fields = {key[6:]: value for key, value in combined.items() if key.startswith("field_")}
    scalars = {key[7:]: value for key, value in combined.items() if key.startswith("scalar_")}
    scalar_groups = {}
    for key, value in combined.items():
        if key.startswith("group_"):
            length, _, encoded = key[6:].partition("_")
            group_length = int(length)
            group, label = encoded[:group_length], encoded[group_length + 1:]
            scalar_groups.setdefault(group, {})[label] = value
    static = {file.stem[7:]: np.load(file) for file in path.glob("static_*.npy")}
    if not batches:
        empty = _empty_records(metadata)
        fields, scalars, scalar_groups = empty["fields"], empty["scalars"], empty["scalar_groups"]
    x_path, y_path = path / "grid_x.npy", path / "grid_y.npy"
    accumulated_meta = metadata.get("accumulated", {})
    accumulated = {name: np.load(path / f"accumulated_{name}.npy", mmap_mode="r")
                   for name in accumulated_meta}
    return Results(combined["time"], fields, scalars, scalar_groups, static,
                   metadata.get("config", {}), np.load(x_path) if x_path.exists() else None,
                   np.load(y_path) if y_path.exists() else None,
                   {key: value for key, value in metadata.items() if key != "config"},
                   accumulated=accumulated, accumulated_meta=accumulated_meta)


def _load_json(path: Path) -> Results:
    batches = sorted(path.glob("batch_*.json"))
    metadata_path = path / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing result metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text())
    version = metadata.get("format_version")
    if version != 3:
        raise ValueError(f"results format v{version} is not supported by this Polarism version; supported: 3")
    data = [json.loads(file.read_text()) for file in batches]

    def decode(value):
        if isinstance(value, list) and value and isinstance(value[0], dict):
            return np.stack([decode(item) for item in value])
        if isinstance(value, dict) and "real" in value and "imag" in value:
            return np.asarray(value["real"]) + 1j * np.asarray(value["imag"])
        return np.asarray(value)

    def combine(section):
        return {name: (np.concatenate([decode(batch[section][name]) for batch in data
                                       if batch["time"]]) if any(batch["time"] for batch in data)
                       else np.empty(0))
                for name in data[0][section]} if data else {}

    fields = combine("fields")
    scalars = combine("scalars")
    groups = {name: {label: (np.concatenate([decode(batch["scalar_groups"][name][label])
                                         for batch in data if batch["time"]]) if any(batch["time"] for batch in data)
                                 else np.empty(0)) for label in labels}
              for name, labels in data[0]["scalar_groups"].items()} if data else {}
    static = {name: decode(value) for name, value in data[0].get("static", {}).items()} if data else {}
    if not any(batch["time"] for batch in data):
        empty = _empty_records(metadata)
        fields, scalars, groups = empty["fields"], empty["scalars"], empty["scalar_groups"]
    x_path, y_path = path / "grid_x.json", path / "grid_y.json"
    accumulated_meta = metadata.get("accumulated", {})
    accumulated = {name: decode(value["value"]) for name, value in accumulated_meta.items()}
    return Results(np.concatenate([np.asarray(batch["time"]) for batch in data]) if data else np.empty(0),
                   fields, scalars, groups, static, metadata.get("config", {}),
                   np.asarray(json.loads(x_path.read_text())) if x_path.exists() else None,
                   np.asarray(json.loads(y_path.read_text())) if y_path.exists() else None,
                   {key: value for key, value in metadata.items() if key != "config"},
                   accumulated=accumulated, accumulated_meta=accumulated_meta)


def load_results(path: str | Path) -> Results | SweepResults:
    """Load one result run from its directory or HDF5 file.

    Parameters
    ----------
    path : str | Path
        str or pathlib.Path; result directory, HDF5 file, or sweep directory.

    Returns
    -------
    Results or SweepResults
        Saved run or sweep data; HDF5 datasets are read lazily.

    Raises
    ------
    FileNotFoundError
        When the requested result is unavailable or its arguments are invalid.
    ValueError
        When the requested result is unavailable or its arguments are invalid."""
    path = Path(path)
    if path.is_file():
        if path.suffix not in (".h5", ".hdf5"):
            raise ValueError(f"Expected an HDF5 result file: {path}")
        return _load_hdf5(path)
    if not path.is_dir():
        raise FileNotFoundError(path)
    if (path / "sweep.json").exists():
        return SweepResults(path)
    if (path / "results.h5").exists():
        return _load_hdf5(path / "results.h5")
    if list(path.glob("batch_*.npz")):
        return _load_npy(path)
    if list(path.glob("batch_*.json")):
        return _load_json(path)
    metadata_path = path / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("storage_format") == "json":
            return _load_json(path)
        if metadata.get("storage_format") == "npy":
            return _load_npy(path)
    raise FileNotFoundError(f"No results found in {path}")
