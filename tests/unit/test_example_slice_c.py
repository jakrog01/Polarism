"""Exercise resume and periodic geometry in the documented plugins."""

from __future__ import annotations

import csv
from types import SimpleNamespace

import numpy as np
import pytest

import importlib
import sys

from polarism.compute_engine import compute_engine
from polarism.config.simulation_parameters import GridParameters
from polarism.grid.grid_registry import available_grids
from polarism.results.observable_registry import available_observables
from polarism.results.storage import StorageContext, available_storages

_EXAMPLE_MODULES = (
    "examples.plugins.polarism_plugins.storage.scalar_csv",
    "examples.plugins.polarism_plugins.observable.center_of_mass",
    "examples.plugins.polarism_plugins.grid.labelled_periodic",
)


@pytest.fixture(scope="module")
def example_classes():
    """Import the example plugins without leaving them in the global registries.

    Yields
    ------
    types.SimpleNamespace
        Attributes ``ScalarCSVStorage``, ``center_of_mass_x`` and
        ``LabelledPeriodicGrid`` taken from the imported example modules.
    """
    registries = (available_grids, available_observables, available_storages)
    snapshots = [dict(registry) for registry in registries]
    before = set(sys.modules)
    storage, observable, grid = (importlib.import_module(name) for name in _EXAMPLE_MODULES)
    try:
        yield SimpleNamespace(
            ScalarCSVStorage=storage.ScalarCSVStorage,
            center_of_mass_x=observable.center_of_mass_x,
            LabelledPeriodicGrid=grid.LabelledPeriodicGrid,
        )
    finally:
        for registry, snapshot in zip(registries, snapshots):
            registry.clear()
            registry.update(snapshot)
        for name in set(sys.modules) - before:
            sys.modules.pop(name, None)


def _save(storage, time, values):
    """Write one scalar frame in the supplied insertion order.

    Parameters
    ----------
    storage : ScalarCSVStorage
        CSV backend receiving the frame.
    time : float
        Simulation time in ps.
    values : dict[str, float]
        Scalar values keyed by result column.
    """
    nodes = [SimpleNamespace(name=name, label=name, units="", save=True, is_field=False)
             for name in values]
    cached = {name: (value, None) for name, value in values.items()}
    storage.add_to_batch(time, nodes, cached=cached)
    storage.finalize()


def test_scalar_csv_resume_trims_and_recovers_columns(tmp_path, example_classes) -> None:
    """Retain checkpoint rows and append in original column order once."""
    fresh = example_classes.ScalarCSVStorage(tmp_path, 1, None, None, None, StorageContext())
    _save(fresh, 0.0, {"beta": 2.0, "alpha": 1.0})
    _save(fresh, 1.0, {"beta": 4.0, "alpha": 3.0})
    _save(fresh, 1.5, {"beta": 8.0, "alpha": 7.0})
    resumed = example_classes.ScalarCSVStorage(
        tmp_path, 1, None, None, None,
        StorageContext(resume=True, resume_time=1.0),
    )
    assert resumed.total_saved == 2
    assert resumed.columns == ["beta", "alpha"]
    _save(resumed, 1.25, {"alpha": 5.0, "beta": 6.0})
    with (tmp_path / "scalars.csv").open(newline="") as stream:
        rows = list(csv.reader(stream))
    assert rows == [
        ["time", "beta", "alpha"],
        ["0.0", "2.0", "1.0"],
        ["1.0", "4.0", "3.0"],
        ["1.25", "6.0", "5.0"],
    ]


def test_scalar_csv_empty_resume_writes_one_header(tmp_path, example_classes) -> None:
    """Handle a resume before the first scalar frame is written."""
    resumed = example_classes.ScalarCSVStorage(
        tmp_path, 1, None, None, None,
        StorageContext(resume=True, resume_time=0.0),
    )
    _save(resumed, 0.0, {"norm": 2.0})
    with (tmp_path / "scalars.csv").open(newline="") as stream:
        rows = list(csv.reader(stream))
    assert rows == [["time", "norm"], ["0.0", "2.0"]]


def test_example_center_stays_at_periodic_seam(example_classes) -> None:
    """Use the circular mean when density straddles periodic endpoints."""
    grid = example_classes.LabelledPeriodicGrid(GridParameters(
        ndim=1, nx=8, lx=8.0, extra={"label": "test"},
        grid_type="example-labelled-periodic",
    ))
    assert grid.grid_type == "example-labelled-periodic"
    state = SimpleNamespace(psi=np.zeros((1, 1, 8), complex))
    state.psi[..., [0, -1]] = 1.0
    node = example_classes.center_of_mass_x(SimpleNamespace())
    measured = float(node.compute_fn(state=state, grid=grid))
    assert measured == pytest.approx(-4.0, abs=1e-12)
    state.psi.fill(0.0)
    assert float(node.compute_fn(state=state, grid=grid)) == 0.0
    state.psi.fill(1.0)
    assert float(node.compute_fn(state=state, grid=grid)) == 0.0


def test_labelled_grid_rejects_empty_label(example_classes) -> None:
    """Reject labels that carry no readable text."""
    with pytest.raises(ValueError, match="grid.extra.label"):
        example_classes.LabelledPeriodicGrid(GridParameters(
            ndim=1, nx=8, lx=8.0, extra={"label": " "},
            grid_type="example-labelled-periodic",
        ))


@pytest.fixture(autouse=True)
def restore_compute_engine(monkeypatch):
    monkeypatch.setattr(compute_engine, "xp", np)
