"""Parameter sweep execution and batch-size selection."""
from __future__ import annotations

from itertools import product
from dataclasses import asdict, replace
from copy import copy, deepcopy
from collections.abc import Iterable
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

from polarism.compute_engine import compute_engine
from polarism.plugins import load_plugins
from polarism.simulation_controller import SimulationController
from polarism.results.reader import load_results
from polarism.results.visitors.storage_visitor import create_run_directory
from polarism.sweep_config import apply_overrides, override_kind
from polarism.noise.stochastic import draw_seed


def autotune_batch_size(limit, timer, *, max_steps=16384, initial_steps=8):
    """Choose the measured maximum throughput, stopping after two drops.

    ``timer(batch_size, steps)`` warms and times that number of steps.

    Parameters
    ----------
    limit : int
        Maximum candidate batch size, in members.
    timer : callable
        Callback timer(batch_size, steps) returning elapsed seconds after warmup.
    max_steps : int
        Maximum timed solver steps per candidate; default 16384.
    initial_steps : int
        Initial timed solver steps per candidate; default 8.

    Returns
    -------
    int
        Measured best batch size, in members.
    """
    if limit < 1:
        raise ValueError("batch size limit must be at least 1")
    choices = [1]
    while choices[-1] * 2 <= limit:
        choices.append(choices[-1] * 2)
    if choices[-1] != limit:
        choices.append(limit)
    best, best_rate, drops, previous = 1, 0.0, 0, 0.0
    for size in choices:
        steps = min(initial_steps, max_steps)
        while True:
            elapsed = timer(size, steps)
            if elapsed >= 0.05 or steps >= max_steps:
                break
            steps = min(steps * 2, max_steps)
        rate = size * steps / max(elapsed, 1e-12)
        if rate > best_rate:
            best, best_rate = size, rate
        drops = drops + 1 if rate < previous else 0
        if drops >= 2:
            break
        previous = rate
    return best


def _cache_file():
    root = os.environ.get("XDG_CACHE_HOME")
    return (Path(root) if root else Path.home() / ".cache") / "polarism" / "sweep_batches.json"


def _write_cache(path, cache):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".sweep_batches_", suffix=".tmp",
                                         delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(cache, handle, indent=2, sort_keys=True)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_manifest(path, manifest):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".sweep_", suffix=".tmp",
                                         delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(manifest, handle, indent=2, default=_json_value)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _probe_bytes(probe_cfg, members):
    import cupy as cp

    pool = cp.get_default_memory_pool()
    plan_cache = cp.fft.config.get_plan_cache()
    plan_cache.clear()
    pool.free_all_blocks()
    before = pool.total_bytes()
    controller = None
    try:
        controller = SimulationController(probe_cfg, members=members)
        controller.solver.advance(controller.model, controller.state, 2)
        cp.cuda.Stream.null.synchronize()
        return max(pool.total_bytes() - before, 0)
    finally:
        del controller
        plan_cache.clear()
        pool.free_all_blocks()


def _is_gpu_oom(exc):
    """Return whether an exception reports exhausted GPU memory.

    Covers CuPy pool allocation failures and cuFFT work-area allocation
    failures (``CUFFT_ALLOC_FAILED``, result code 2).
    """
    import cupy as cp

    if isinstance(exc, cp.cuda.memory.OutOfMemoryError):
        return True
    cufft = sys.modules.get("cupy.cuda.cufft")
    return cufft is not None and isinstance(exc, cufft.CuFFTError) and exc.result == 2


def _manifest_layout(planned, count):
    mapping = [None] * count
    for batch_index, batch in enumerate(planned):
        for position, index in enumerate(batch["indices"]):
            mapping[index] = {"group": batch["group"], "batch": batch_index,
                              "position": position}
    return mapping, [batch["size"] for batch in planned]


def _gpu_cache_key(cfg, overrides):
    import cupy as cp

    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())["name"]
    if isinstance(device, bytes):
        device = device.decode()
    names = sorted({key for member in overrides for key in member})
    return json.dumps([device, _config_signature(cfg), names], sort_keys=True)


def _json_value(value):
    """Convert NumPy scalars while preserving the manifest's numeric values.
    """
    if hasattr(value, "item") and getattr(value, "size", 1) == 1:
        return value.item()
    raise TypeError(f"Sweep value {value!r} cannot be encoded as JSON")


def _config_signature(cfg):
    """Capture settings that determine stored simulation frames.
    """
    data = asdict(cfg)
    if data["solver"]["k_max_um"] is None:
        del data["solver"]["k_max_um"]
    relevant = {name: data[name] for name in ("grid", "solver", "reservoir", "physics",
                                              "terms", "initial_condition", "laser", "potential", "drive",
                                              "boundary_condition", "stop", "compute_engine", "noise")}
    return json.loads(json.dumps(relevant, default=_json_value))


class Sweep:
    """Run Cartesian-product or zipped config overrides in deterministic order.

    Multiple-laser entries use ``lasers[1].delay`` or
    ``lasers[1].extra.name`` with zero-based indices into the laser YAML file.
    ``run`` returns saved sweep results when output is enabled, otherwise a
    list of dictionaries with final ``psi`` and ``reservoir`` arrays.


    Attributes
    ----------
    cfg : Config
        Current run configuration.
    mode : str
        Combination rule, 'product' or 'zip'.
    members : list[dict]
        Ordered override mapping for each sweep member.
    groups : list[dict]
        Members grouped by overrides that cannot vary within a batch.
    run_directory : pathlib.Path or None
        Output directory assigned when run starts.
    """

    def __init__(self, cfg, parameters, mode="product"):
        """Build ordered members and partition overrides by batchability.

        Parameters
        ----------
        cfg : Config
            Base configuration copied for each member; field values carry their declared physical units.
        parameters : dict[str, sequence]
            Dotted sweep paths mapped to nonempty sequences of values in each configuration field’s native units.
        mode : str
            Sweep combination rule, 'product' or 'zip'; default 'product'.

        Raises
        ------
        ValueError
            Raised for an unknown override path, invalid mode, empty parameter
            sequence, unequal zip lengths, or a view member outside the sweep.
        """
        load_plugins()
        self._requested_cfg = cfg
        if mode not in {"product", "zip"}:
            raise ValueError("mode must be 'product' or 'zip'")
        if not isinstance(parameters, dict):
            raise ValueError("parameters must map dotted paths to sequences")
        keys = list(parameters)
        if not keys:
            raise ValueError("sweep parameters must contain at least one path")
        for key in keys:
            override_kind(key)
        values = []
        for key in keys:
            value = parameters[key]
            if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
                raise ValueError(f"sweep parameter {key!r} must be a nonempty sequence, not a string or scalar")
            values.append(list(value))
        if any(not values_for_key for values_for_key in values):
            raise ValueError("sweep parameter sequences must be nonempty")
        if mode == "zip" and len({len(value) for value in values}) > 1:
            raise ValueError("zip sweep parameter sequences must have equal lengths")
        rows = product(*values) if mode == "product" else zip(*values)
        self.cfg = cfg
        self.run_directory = None
        self.mode = mode
        self.members = [dict(zip(keys, row)) for row in rows]
        if cfg.result.view_member >= len(self.members):
            raise ValueError("result.view_member is outside the sweep")
        self.groups = []
        self._batch_cache_keys = {}
        grouped = {}
        for index, member in enumerate(self.members):
            apply_overrides(cfg, member, allow_groups=True)
            group_values = {key: value for key, value in member.items()
                            if override_kind(key) == "group"}
            signature = json.dumps(group_values, sort_keys=True, default=str)
            if signature not in grouped:
                grouped[signature] = {"overrides": group_values, "indices": []}
                self.groups.append(grouped[signature])
            grouped[signature]["indices"].append(index)

    def _gpu_batch_size(self, cfg, overrides, group_index=None):
        import cupy as cp

        probe_cfg = deepcopy(cfg)
        probe_cfg.result.save_results = False
        probe_cfg.result.real_time_view = False
        probe_cfg.result.animate = False
        probe_cfg.result.view_member = 0
        probe_cfg.checkpoint.every = 0
        probe_cfg.checkpoint.path = None
        probe_cfg.checkpoint.resume_from = None
        count = len(overrides)
        settings = cfg.sweep
        cache_key = _gpu_cache_key(cfg, overrides)
        if group_index is not None:
            self._batch_cache_keys[group_index] = cache_key
        cache_file = _cache_file()
        try:
            cache = json.loads(cache_file.read_text())
        except (OSError, ValueError):
            cache = {}
        cached = cache.get(cache_key)
        if settings.batch_size is not None:
            limit = min(count, settings.batch_size)
            if isinstance(cached, dict) and cached.get("version") == 4:
                limit = min(limit, cached["choice"])
            return limit
        try:
            b1 = _probe_bytes(probe_cfg, overrides[:1])
        except Exception as exc:
            if not _is_gpu_oom(exc):
                raise
            raise RuntimeError("one GPU sweep member exceeds available device memory") from exc
        if count == 1:
            limit = 1
        else:
            try:
                b2 = _probe_bytes(probe_cfg, overrides[:2])
            except Exception as exc:
                if not _is_gpu_oom(exc):
                    raise
                limit = 1
            else:
                per_member = max(b2 - b1, 1)
                fixed = max(b1 - per_member, 0)
                free, _ = cp.cuda.runtime.memGetInfo()
                limit = max(1, int((free * settings.memory_fraction - fixed) // per_member))
                limit = min(count, limit)
        if settings.max_batch is not None:
            limit = min(limit, settings.max_batch)
        if (isinstance(cached, dict) and cached.get("version") == 4
                and cached.get("limit", 0) >= limit):
            return min(limit, cached["choice"])

        max_steps = min(16384, max(1, round(cfg.solver.total_time / cfg.solver.dt)))

        def timer(size, steps):
            try:
                controller = SimulationController(probe_cfg, members=overrides[:size])
                solver = controller.solver
                args = (controller.model, controller.state)
                solver.advance(*args, steps)
                cp.cuda.Stream.null.synchronize()
                start = time.perf_counter()
                solver.advance(*args, steps)
                cp.cuda.Stream.null.synchronize()
                return max(time.perf_counter() - start, 1e-12)
            except Exception as exc:
                if not _is_gpu_oom(exc):
                    raise
                cp.fft.config.get_plan_cache().clear()
                cp.get_default_memory_pool().free_all_blocks()
                if size == 1:
                    raise RuntimeError("one GPU sweep member exceeds available device memory") from exc
                return math.inf

        choice = autotune_batch_size(limit, timer, max_steps=max_steps)
        try:
            cache[cache_key] = {"choice": choice, "limit": limit, "version": 4}
            _write_cache(cache_file, cache)
        except OSError:
            pass
        return choice

    def _cap_batch_cache(self, group_index, size):
        cache_key = self._batch_cache_keys.get(group_index)
        if cache_key is None:
            group = self.groups[group_index]
            cfg = apply_overrides(self.cfg, group["overrides"], allow_groups=True)
            overrides = [{key: value for key, value in self.members[index].items()
                          if override_kind(key) == "batch"} for index in group["indices"]]
            cache_key = _gpu_cache_key(cfg, overrides)
            self._batch_cache_keys[group_index] = cache_key
        cache_file = _cache_file()
        try:
            cache = json.loads(cache_file.read_text())
        except (OSError, ValueError):
            cache = {}
        existing = cache.get(cache_key)
        valid = isinstance(existing, dict) and existing.get("version") == 4
        choice = min(size, existing["choice"]) if valid else size
        group_count = len(self.groups[group_index]["indices"])
        limit = max(group_count, existing.get("limit", 0)) if valid else group_count
        cache[cache_key] = {"choice": choice, "limit": limit, "version": 4}
        try:
            _write_cache(cache_file, cache)
        except OSError:
            pass

    def run(self, resume: str | Path | None = None):
        """Execute batches, optionally resuming a sweep directory.

        Parameters
        ----------
        resume : str or pathlib.Path or None
            Existing sweep directory to resume; None starts a new sweep or uses checkpoint.resume_from.

        Returns
        -------
        SweepResults or list[dict[str, object]] or None
            Saved sweep reader when output is enabled. Otherwise one dict per
            member contains final ``psi`` and ``reservoir`` CPU arrays with
            spatial shape ``(ny, nx)`` or ``(nx,)`` and optional component
            axes. Returns None after a requested stop.

        Raises
        ------
        ValueError
            Raised when output has no storage format, or when the requested
            resume manifest differs in sweep parameters or simulation settings.
        """
        from polarism import __version__

        checkpoint = self.cfg.checkpoint
        self._batch_cache_keys = {}
        source = resume or checkpoint.resume_from
        self.cfg = copy(self._requested_cfg)
        self.cfg.noise = replace(self.cfg.noise)
        if self.cfg.noise.seed is None:
            if source:
                saved_manifest = json.loads((Path(source) / "sweep.json").read_text())
                self.cfg.noise.seed = int(saved_manifest["seed"])
            else:
                self.cfg.noise.seed = draw_seed()
        member_seeds = [self.cfg.noise.seed if member.get("noise.seed") is None
                        else int(member["noise.seed"]) for member in self.members]
        output = self.cfg.result.save_results
        if output and not (self.cfg.result.formats or self.cfg.result.save_hdf5
                           or self.cfg.result.save_npy or self.cfg.result.save_json):
            raise ValueError("sweep output requires at least one storage format")
        checkpoint_enabled = bool(checkpoint.every or checkpoint.path or source)
        run_dir = Path(source) if source else (
            create_run_directory(self.cfg.result.output_directory)
            if output or checkpoint_enabled else None
        )
        self.run_directory = run_dir
        manifest_path = run_dir / "sweep.json" if run_dir is not None else None
        if source:
            manifest = json.loads(manifest_path.read_text())
            normalized = json.loads(json.dumps(self.members, default=_json_value))
            if manifest["parameters"] != normalized or manifest["mode"] != self.mode:
                raise ValueError("sweep parameters or mode differ from the saved sweep")
            if manifest.get("config_signature") != _config_signature(self.cfg):
                raise ValueError("sweep simulation config differs from the saved sweep")
            planned = manifest["batches"]
        else:
            planned = []
            for group_index, group in enumerate(self.groups):
                cfg = apply_overrides(self.cfg, group["overrides"], allow_groups=True)
                indices = group["indices"]
                overrides = [{key: value for key, value in self.members[index].items()
                              if override_kind(key) == "batch"} for index in indices]
                compute_engine.configure(cfg.compute_engine)
                size = (self._gpu_batch_size(cfg, overrides, group_index) if compute_engine.use_gpu
                        else cfg.sweep.batch_size or len(indices))
                if cfg.sweep.max_batch is not None:
                    size = min(size, cfg.sweep.max_batch)
                for offset in range(0, len(indices), size):
                    planned.append({"group": group_index, "indices": indices[offset:offset + size],
                                    "size": len(indices[offset:offset + size])})
            if manifest_path is not None:
                mapping, batch_sizes = _manifest_layout(planned, len(self.members))
                manifest = {"format_version": 1, "polarism_version": __version__,
                            "mode": self.mode, "parameter_keys": list(self.members[0]),
                            "parameters": self.members, "members": mapping,
                            "batches": planned, "batch_sizes": batch_sizes,
                            "config_signature": _config_signature(self.cfg),
                            "seed": self.cfg.noise.seed,
                            "member_seeds": member_seeds}
                _write_manifest(manifest_path, manifest)

        results = [None] * len(self.members)
        batch_index = 0
        while batch_index < len(planned):
            batch = planned[batch_index]
            group = self.groups[batch["group"]]
            cfg = apply_overrides(self.cfg, group["overrides"], allow_groups=True)
            compute_engine.configure(cfg.compute_engine)
            indices = batch["indices"]
            local = [{key: value for key, value in self.members[index].items()
                      if override_kind(key) == "batch"} for index in indices]
            if cfg.result.real_time_view or cfg.result.animate:
                selected = self.cfg.result.view_member
                cfg.result.real_time_view &= selected in indices
                cfg.result.animate &= selected in indices
                cfg.result.view_member = indices.index(selected) if selected in indices else 0
            else:
                cfg.result.view_member = 0
            batch_dir = run_dir / f"batch_{batch_index:03d}" if run_dir is not None else None
            if cfg.result.animate and run_dir is not None and cfg.result.animation_output is None:
                cfg.result.animation_output = str(run_dir / "animation.mp4")
            if batch_dir is not None:
                batch_dir.mkdir(parents=True, exist_ok=True)
                if output and (batch_dir / "complete").exists():
                    batch_index += 1
                    continue
            if checkpoint_enabled and batch_dir is not None:
                cfg.checkpoint.path = str(batch_dir / "checkpoint.h5")
                cfg.checkpoint.resume_from = (cfg.checkpoint.path if
                                               (batch_dir / "checkpoint.h5").exists() else None)
            else:
                cfg.checkpoint.resume_from = None
            if compute_engine.use_gpu:
                import cupy as cp

                controller = None
                try:
                    controller = SimulationController(cfg, members=local, output_dir=batch_dir if output else None,
                                                      member_indices=indices)
                    controller.run()
                except Exception as exc:
                    if not _is_gpu_oom(exc):
                        raise
                    del controller
                    cp.fft.config.get_plan_cache().clear()
                    cp.get_default_memory_pool().free_all_blocks()
                    if len(indices) == 1:
                        raise RuntimeError("one GPU sweep member exceeds available device memory") from exc
                    midpoint = (len(indices) + 1) // 2
                    halves = [indices[:midpoint], indices[midpoint:]]
                    planned[batch_index:batch_index + 1] = [
                        {"group": batch["group"], "indices": half, "size": len(half)}
                        for half in halves
                    ]
                    if batch_dir is not None and batch_dir.exists():
                        shutil.rmtree(batch_dir, ignore_errors=False)
                    if manifest_path is not None:
                        manifest["members"], manifest["batch_sizes"] = _manifest_layout(planned, len(self.members))
                        manifest["batches"] = planned
                        _write_manifest(manifest_path, manifest)
                    self._cap_batch_cache(batch["group"], max(len(half) for half in halves))
                    continue
            else:
                controller = SimulationController(cfg, members=local, output_dir=batch_dir if output else None,
                                                  member_indices=indices)
                controller.run()
            if controller._stop_requested:
                return None
            if batch_dir is not None:
                (batch_dir / "complete").touch()
            if not output:
                psi = controller.state.psi
                fields = tuple(field[:, 0] if controller.state.batched else field[0, 0]
                               for field in controller.reservoir.get_state())
                for position, index in enumerate(indices):
                    member_psi = psi[position] if len(local) > 1 else psi
                    member_fields = tuple(field[position] if len(local) > 1 else field
                                          for field in fields)
                    results[index] = {"psi": compute_engine.to_cpu(member_psi).copy(),
                                      "reservoir": tuple(compute_engine.to_cpu(field).copy() for field in member_fields)}
            batch_index += 1
        return load_results(run_dir) if output else results
