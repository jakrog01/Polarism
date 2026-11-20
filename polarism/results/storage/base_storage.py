"""Shared result storage helpers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAX_BATCH_BYTES = 256 * 1024**2


@dataclass(frozen=True)
class StorageContext:
    """Run storage state: member count, ordered indices and seeds, resume flag, and saved resume time.

    ``members`` is the batch size when member output is present. ``member_indices``
    maps batch positions to sweep positions, and ``member_seeds`` records their
    noise seeds. ``resume`` reopens existing output, while ``resume_time`` is
    the last restored simulation time used to trim saved frames.


    Attributes
    ----------
    members : int or None
        Number of sweep members, or None for an unbatched run.
    member_indices : tuple[int, ...] or None
        Global sweep indices in local member order.
    member_seeds : tuple[int, ...] or None
        Noise seeds in local member order.
    resume : bool
        Whether existing storage is reopened.
    resume_time : float or None
        Restored simulation time in ps.
    """
    members: int | None = None
    member_indices: tuple[int, ...] | None = None
    member_seeds: tuple[int, ...] | None = None
    resume: bool = False
    resume_time: float | None = None


class BaseStorage(ABC):
    """Store result batches in a common format.

    Attributes
    ----------
    output_dir : pathlib.Path
        Destination directory.
    batch_size : int
        Maximum buffered frame count.
    batch_count : int
        Current buffered frame count.
    total_saved : int
        Frames written by this storage instance.
    time_buffer : list[float]
        Buffered times in ps.
    field_buffers : dict[str, list[numpy.ndarray]]
        Buffered spatial fields in result-node units.
    scalar_buffers : dict[str, list[float]]
        Buffered scalar observables.
    scalar_group_buffers : dict
        Buffered labelled scalar groups.
    static_fields : dict[str, numpy.ndarray]
        Spatial fields saved once, in each node's declared units.
    node_metadata : dict[str, dict[str, str]]
        Display labels and declared units keyed by node name.
    members : int or None
        Number of sweep members, or None for an unbatched run.
    ndim : int
        Number of spatial dimensions, 1 or 2.
    components : int
        Condensate component count, 1 or 2.
    reservoir_components : int
        Reservoir component count, 1 or 2.
    """
    output_dir: Path
    batch_size: int
    batch_count: int
    total_saved: int

    time_buffer: list[float]
    field_buffers: dict[str, list[np.ndarray]]
    scalar_buffers: dict[str, list[float]]
    scalar_group_buffers: dict[str, dict[str, list[float]]]

    def __init__(self, output_dir: Path, batch_size: int) -> None:
        """Set up common storage buffers.

        Parameters
        ----------
        output_dir : pathlib.Path
            Directory receiving result files.
        batch_size : int
            Maximum number of saved time samples buffered before a write.
        """
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.batch_size = batch_size
        self.batch_count = 0
        self.batch_bytes = 0
        self.total_saved = 0

        self.time_buffer = []
        self.field_buffers = {}
        self.scalar_buffers = {}
        self.scalar_group_buffers = {}
        self.static_fields: dict[str, np.ndarray] = {}
        self.node_metadata: dict[str, dict[str, str]] = {}
        self.members: int | None = None
        self.ndim = 2
        self.components = 1
        self.reservoir_components = 1

    def dataset_metadata(self, name: str, *, static: bool = False, field: bool = False) -> dict:
        """Describe public dimensions and physical units of a saved array.

        Parameters
        ----------
    name : str
        Saved result-node name used to select axis names and physical units.
        static : bool
            Whether the saved array has no time axis; default False.
    field : bool
        Whether to append spatial and component axes; default False.

        Returns
        -------
        dict[str, object]
            Label, ordered dimension names, and physical units for the dataset.
        """
        axes = (["y", "x"] if self.ndim == 2 else ["x"])
        if name == "momentum_density" or self.components == 2 and name in {"momentum_density_plus", "momentum_density_minus"}:
            axes = [f"k{axis}" for axis in axes]
        dims = ([] if static else ["time"])
        if self.members is not None:
            dims.append("member")
        if field:
            if name == "stokes":
                dims.append("stokes")
            elif (self.components == 2 and
                  (name in {"psi", "density", "momentum_density", "current_x", "current_y", "vortex_charge", "drive"}
                   or name in {"nR", "nA", "nI", "N_R", "N_I"} and self.reservoir_components == 2)):
                dims.append("component")
            dims.extend(axes)
        units = self.node_metadata.get(name, {}).get("units", "")
        if name == "density" or self.components == 2 and name in {"density_plus", "density_minus", "stokes"} or name.startswith(("N_R", "nR", "nA", "nI")):
            units = f"µm^-{self.ndim}"
        elif name == "psi":
            units = f"µm^-{self.ndim / 2:g}"
        elif name == "potential":
            units = "meV"
        return {**self.node_metadata.get(name, {"label": name}), "dims": dims, "units": units}

    def add_to_batch(self, t: float, nodes: list, **context) -> None:
        """Add one result step to the current batch.

        Parameters
        ----------
    t : float
        Time of this saved sample in ps.
        nodes : list[ResultNode]
            Result nodes in manager order, with save/expose flags and unit metadata.
        context : mapping
            Cached node pairs and optional scalar groups for this time sample.

        Raises
        ------
    ValueError
        Raised if a batched scalar or scalar-group value lacks one entry
        per member.
        """
        cached = context.get("cached", {})
        self.time_buffer.append(t)

        for node in nodes:
            if not node.save:
                continue
            self.node_metadata[node.name] = {
                "label": node.label or node.name,
                **({"units": node.units} if node.units is not None else {}),
            }

            field, reduced = cached[node.name]
            if node.is_field:
                if node.static:
                    if node.name not in self.static_fields:
                        static = field
                        if self.members is not None and field.ndim == 3 and all(
                            np.array_equal(field[0], item) for item in field[1:]
                        ):
                            static = field[0]
                        self.static_fields[node.name] = static
                        self.write_static(node.name, static)
                    continue
                if node.name not in self.field_buffers:
                    self.field_buffers[node.name] = []
                self.field_buffers[node.name].append(field)
                self.batch_bytes += field.nbytes
            else:
                if node.name not in self.scalar_buffers:
                    self.scalar_buffers[node.name] = []
                value = field if reduced is None else reduced
                if self.members is not None and np.shape(value) != (self.members,):
                    raise ValueError(f"batched scalar {node.name!r} must have one value per member")
                self.scalar_buffers[node.name].append(
                    np.asarray(value) if self.members is not None else float(value)
                )

        scalar_groups = context.get("scalar_groups", {})
        for group_name, values in scalar_groups.items():
            if group_name not in self.scalar_group_buffers:
                self.scalar_group_buffers[group_name] = {}
            for label, value in values.items():
                if self.members is not None and np.shape(value) != (self.members,):
                    raise ValueError(f"batched scalar group {group_name}/{label} must have one value per member")
                if label not in self.scalar_group_buffers[group_name]:
                    self.scalar_group_buffers[group_name][label] = []
                self.scalar_group_buffers[group_name][label].append(
                    np.asarray(value) if self.members is not None else float(value)
                )

        self.batch_count += 1

        if self.batch_count >= self.batch_size or self.batch_bytes >= MAX_BATCH_BYTES:
            self.dump_batch()

    @abstractmethod
    def dump_batch(self) -> None:
        """Write the current batch to disk.
        """
        pass

    @abstractmethod
    def write_static(self, name: str, field: np.ndarray) -> None:
        """Write a field shared by every frame.

        Parameters
        ----------
    name : str
        Saved result-node name.
    field : numpy.ndarray
        Spatial values with shape ``(ny, nx)`` or ``(nx,)``, optionally
        prefixed by member or component axes; units follow the result node.
        """
        pass

    @abstractmethod
    def finalize(self) -> None:
        """Flush remaining data and close resources.
        """
        pass

    def flush(self) -> None:
        """Persist all buffered frames without closing the storage.
        """
        if self.batch_count > 0:
            self.dump_batch()

    def set_stop_times(self, stop_times) -> None:
        """Optionally write final stop times to backend metadata.

        Parameters
        ----------
        stop_times : array_like
            Per-member final simulation times in ps.
        """
        pass

    def _clear_buffers(self) -> None:
        """Clear all in-memory buffers.
        """
        self.time_buffer.clear()
        self.field_buffers.clear()
        self.scalar_buffers.clear()
        self.scalar_group_buffers.clear()
        self.batch_count = 0
        self.batch_bytes = 0
