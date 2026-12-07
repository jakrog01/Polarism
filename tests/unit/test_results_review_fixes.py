from __future__ import annotations

import json
import os

import h5py
import numpy as np
import pytest

from polarism import Config
from polarism.results import BaseStorage, ResultNode, StorageContext, load_results
from polarism.results.reader import _MemberDataset, _ScalarComponentDataset, _SweepDataset
from polarism.results.storage import HDF5Storage, JSONStorage, NPYStorage


STORAGES = {"hdf5": HDF5Storage, "npy": NPYStorage, "json": JSONStorage}


def node(name, *, field=True, static=False, units=None):
    return ResultNode(name, lambda **ctx: None, lambda value: value,
                      "magma" if field else None, None, False, True,
                      is_field=field, static=static, units=units)


def make_storage(path, kind, *, members=None, ndim=2, spin="scalar", resume=False, config=None):
    cfg = config or Config()
    cfg.grid.ndim = ndim
    cfg.grid.nx = 4
    cfg.grid.ny = 3
    cfg.physics.spin = spin
    cfg.result.compression = "none"
    context = StorageContext(members=members,
                             member_indices=tuple(range(members)) if members is not None else None,
                             resume=resume)
    x = np.arange(4.0)
    y = np.arange(3.0) if ndim == 2 else None
    return STORAGES[kind](path, 8, cfg, x, y, context)


def write_sweep(path, kind, *, ndim=2, spin="scalar", static=None, accumulated=None):
    batch = path / "batch_000"
    storage = make_storage(batch, kind, members=2, ndim=ndim, spin=spin)
    spatial = (3, 4) if ndim == 2 else (4,)
    density = np.arange(2 * np.prod(spatial), dtype=float).reshape((2, *spatial))
    nodes = [node("density", units=f"µm^-{ndim}"), node("norm", field=False)]
    cached = {"density": (density, None), "norm": (np.array([1.0, 2.0]), None)}
    if static is not None:
        nodes.append(node("drive", static=True))
        cached["drive"] = (static, None)
    for t in (0.0, 1.0):
        storage.add_to_batch(t, nodes, cached=cached,
                             scalar_groups={"P_lasers": {"laser_0": np.array([3.0, 4.0])}})
    if accumulated is not None:
        from polarism.results.accumulators import AccumulatedResult
        values = {"spectrum_k": AccumulatedResult("spectrum_k", accumulated,
                                                  ["member", "E", "kx"], "", "spectrum", False, True),
                  "spectrum_k_energy": AccumulatedResult("spectrum_k_energy",
                                                         np.broadcast_to(np.arange(accumulated.shape[1]),
                                                                         (2, accumulated.shape[1])),
                                                         ["member", "E"], "meV")}
        storage.write_accumulated(values, {name: {"samples": 2} for name in values})
    storage.finalize()
    manifest = {"parameters": [{"laser.P0": 0.1}, {"laser.P0": 0.2}],
                "parameter_keys": ["laser.P0"], "batches": [0], "batch_sizes": [2],
                "members": [{"batch": 0, "position": 0}, {"batch": 0, "position": 1}]}
    path.mkdir(exist_ok=True)
    (path / "sweep.json").write_text(json.dumps(manifest))
    return density


@pytest.mark.parametrize("kind", STORAGES)
def test_sweep_indexing_and_empty_selection(tmp_path, kind):
    data = write_sweep(tmp_path / "sweep", kind)
    with load_results(tmp_path / "sweep") as sweep:
        member = sweep.member(1)
        expected = np.stack([data[1], data[1]])
        np.testing.assert_array_equal(member.fields["density"][:, 1:3], expected[:, 1:3])
        np.testing.assert_array_equal(member.fields["density"][0, 1:3], expected[0, 1:3])
        np.testing.assert_array_equal(member.fields["density"][..., 2], expected[..., 2])
        np.testing.assert_array_equal(member.fields["density"][...], expected)
        np.testing.assert_array_equal(member.scalar_groups["P_lasers"]["laser_0"][:], [4, 4])
        combined = sweep.fields["density"][:]
        np.testing.assert_array_equal(sweep.fields["density"][...], combined)
        np.testing.assert_array_equal(sweep.fields["density"][..., 2], combined[..., 2])
        assert sweep.fields["density"][:, 0:0].shape == (2, 0, 3, 4)
        assert len(member.fields["density"]) == 2
        assert member.fields["density"].size == 24
        assert len(sweep.fields["density"]) == 2
        assert sweep.fields["density"].size == 48
        assert member.config["laser"]["P0"] == 0.2


@pytest.mark.parametrize("kind", STORAGES)
@pytest.mark.parametrize("ndim", [1, 2])
def test_static_spinor_dims_and_member_view(tmp_path, kind, ndim):
    spatial = (3, 4) if ndim == 2 else (4,)
    drive = np.arange(2 * 2 * np.prod(spatial)).reshape((2, 2, *spatial))
    write_sweep(tmp_path / "sweep", kind, ndim=ndim, spin="spinor", static=drive)
    with load_results(tmp_path / "sweep") as sweep:
        np.testing.assert_array_equal(sweep.member(1).static["drive"][:], drive[1])
        if kind == "hdf5":
            with h5py.File(tmp_path / "sweep" / "batch_000" / "results.h5") as handle:
                assert len(handle["static/drive"].attrs["dims"]) == drive.ndim
        else:
            metadata = json.loads((tmp_path / "sweep" / "batch_000" / "metadata.json").read_text())
            assert metadata["datasets"]["static/drive"]["dims"] == ["member", "component", *(["y"] if ndim == 2 else []), "x"]


@pytest.mark.parametrize("kind", STORAGES)
def test_accumulated_member_axis(tmp_path, kind):
    accumulated = np.arange(2 * 3 * 4).reshape(2, 3, 4)
    write_sweep(tmp_path / "sweep", kind, ndim=1, accumulated=accumulated)
    with load_results(tmp_path / "sweep") as sweep:
        np.testing.assert_array_equal(sweep.member(1).accumulated["spectrum_k"][:], accumulated[1])
        np.testing.assert_array_equal(sweep.mean("spectrum_k"), accumulated.mean(axis=0))


def test_npy_group_names_with_underscores(tmp_path):
    storage = make_storage(tmp_path, "npy")
    storage.add_to_batch(0.0, [], scalar_groups={"P_lasers": {"laser_0": 2.0},
                                                   "group_a": {"label_b_c": 3.0}})
    storage.finalize()
    with load_results(tmp_path) as result:
        assert result.scalar_groups["P_lasers"]["laser_0"][0] == 2.0
        assert result.scalar_groups["group_a"]["label_b_c"][0] == 3.0


@pytest.mark.parametrize("kind", STORAGES)
def test_units_and_scalar_group_metadata_are_node_local(tmp_path, kind):
    storage = make_storage(tmp_path, kind, ndim=1)
    density = node("density", units="µm^-1")
    storage.add_to_batch(0.0, [density], cached={"density": (np.ones(4), None)},
                         scalar_groups={"other": {"density": 7.0}})
    storage.finalize()
    if kind == "hdf5":
        with h5py.File(tmp_path / "results.h5") as handle:
            assert handle["fields/density"].attrs["units"] == "µm^-1"
            assert handle["scalar_groups/other/density"].attrs["units"] == ""
    else:
        metadata = json.loads((tmp_path / "metadata.json").read_text())["datasets"]
        assert metadata["fields/density"]["units"] == "µm^-1"
        assert metadata["scalar_groups/other/density"]["units"] == ""


def test_laser_entry_override_in_member_config(tmp_path):
    write_sweep(tmp_path / "sweep", "json")
    path = tmp_path / "sweep" / "sweep.json"
    manifest = json.loads(path.read_text())
    manifest["parameters"] = [{"lasers[1].delay": 1.0}, {"lasers[1].delay": 2.0}]
    manifest["parameter_keys"] = ["lasers[1].delay"]
    path.write_text(json.dumps(manifest))
    with load_results(tmp_path / "sweep") as sweep:
        assert sweep.member(1).config["laser"]["entry_overrides"]["1"]["delay"] == 2.0
        assert sweep.member(1).attrs["parameters"]["lasers[1].delay"] == 2.0


@pytest.mark.parametrize("ndim", [1, 2])
def test_unbatched_json_coordinates(tmp_path, ndim):
    storage = make_storage(tmp_path, "json", ndim=ndim)
    storage.add_to_batch(0.0, [], cached={})
    storage.finalize()
    with load_results(tmp_path) as result:
        np.testing.assert_array_equal(result.x, np.arange(4.0))
        np.testing.assert_allclose(result.kx, 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(4)))
        if ndim == 2:
            np.testing.assert_array_equal(result.y, np.arange(3.0))
            np.testing.assert_allclose(result.ky, 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(3)))
        else:
            assert result.y is None


def test_base_storage_optional_methods_and_context(tmp_path):
    class Minimal(BaseStorage):
        def dump_batch(self):
            self._clear_buffers()

        def write_static(self, name, field):
            pass

        def finalize(self):
            self.flush()

    storage = Minimal(tmp_path, 2)
    storage.write_accumulated({}, {})
    storage.set_step_statistics({"accepted": 1})
    with pytest.raises(ValueError, match="member_indices"):
        StorageContext(members=2)


@pytest.mark.parametrize("kind", STORAGES)
def test_resume_metadata_policy(tmp_path, kind):
    first = make_storage(tmp_path, kind)
    first.add_to_batch(0.0, [node("density")], cached={"density": (np.ones((3, 4)), None)})
    first.finalize()
    if kind == "hdf5":
        with h5py.File(tmp_path / "results.h5", "r+") as handle:
            handle.attrs["polarism_version"] = "old"
        resumed = make_storage(tmp_path, kind, resume=True)
        resumed.finalize()
        with h5py.File(tmp_path / "results.h5") as handle:
            assert handle.attrs["polarism_version"] != "old"
            assert "fields/density" in handle
    else:
        path = tmp_path / "metadata.json"
        previous = json.loads(path.read_text())
        previous["polarism_version"] = "old"
        path.write_text(json.dumps(previous))
        resumed = make_storage(tmp_path, kind, resume=True)
        resumed.finalize()
        metadata = json.loads(path.read_text())
        assert metadata["polarism_version"] != "old"
        assert "fields/density" in metadata["datasets"]


@pytest.mark.parametrize("kind", ["npy", "json"])
def test_batch_replace_is_atomic(tmp_path, kind, monkeypatch):
    import polarism.results.storage.resume as resume
    calls = []
    original = os.replace

    def replace(source, target):
        calls.append((source, target))
        return original(source, target)

    monkeypatch.setattr(resume.os, "replace", replace)
    storage = make_storage(tmp_path, kind)
    storage.add_to_batch(0.0, [], cached={})
    storage.finalize()
    assert len(calls) == 1
    assert calls[0][1].name == f"batch_000000.{ 'npz' if kind == 'npy' else 'json'}"
    assert not list(tmp_path.glob(".batch_*"))


def test_hdf5_version_rejected_before_handle_stays_open(tmp_path):
    path = tmp_path / "results.h5"
    with h5py.File(path, "w") as handle:
        handle.attrs["format_version"] = 2
    with pytest.raises(ValueError, match="format v2"):
        make_storage(tmp_path, "hdf5", resume=True)
    with h5py.File(path, "r+") as handle:
        assert handle.attrs["format_version"] == 2


def test_sweep_closes_opened_batches_on_failure(tmp_path, monkeypatch):
    from polarism.results import reader
    path = tmp_path / "sweep"
    path.mkdir()
    (path / "sweep.json").write_text(json.dumps({"parameters": [], "parameter_keys": [],
                                                  "batches": [0, 1], "members": []}))
    class Opened:
        closed = False

        def close(self):
            self.closed = True

    opened = Opened()
    calls = 0

    def load(_):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("batch failed")
        return opened

    monkeypatch.setattr(reader, "load_results", load)
    with pytest.raises(RuntimeError, match="batch failed"):
        reader.SweepResults(path)
    assert opened.closed


def test_wrapper_lengths_and_loader_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="No results found"):
        load_results(tmp_path)
    (tmp_path / "batch_000000.npz").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="Missing result metadata"):
        load_results(tmp_path)
    array = np.zeros((2, 1, 3))
    class Dataset:
        shape = array.shape
        dtype = array.dtype
        attrs = {"dims": ["time", "component", "x"]}

        def __getitem__(self, key):
            return array[key]

    wrapped = _ScalarComponentDataset(Dataset())
    assert len(wrapped) == 2 and wrapped.size == 6
    member = _MemberDataset(np.zeros((2, 3, 4)), 1)
    assert len(member) == 2 and member.size == 8
    sweep = _SweepDataset([np.zeros((2, 3, 4))], [(0, 0)])
    assert len(sweep) == 2 and sweep.size == 8


@pytest.mark.parametrize("kind", ["npy", "json"])
def test_fully_trimmed_run_loads_empty(tmp_path, kind):
    from polarism.results.storage.resume import trim_saved_frames
    storage = make_storage(tmp_path, kind)
    nodes = [node("density")]
    cached = {"density": (np.ones((3, 4)), None)}
    if kind == "json":
        nodes.append(node("pump", static=True))
        cached["pump"] = (np.ones((3, 4)), None)
    storage.add_to_batch(0.0, nodes, cached=cached)
    storage.finalize()
    trim_saved_frames(tmp_path, -1.0, (kind,), compressed=False)
    with load_results(tmp_path) as result:
        assert result.time.shape == (0,)
        assert result.fields["density"].shape == (0, 3, 4)
        if kind == "json":
            np.testing.assert_array_equal(result.static["pump"], np.ones((3, 4)))
