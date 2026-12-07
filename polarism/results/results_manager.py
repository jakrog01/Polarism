"""Result visitor management."""
from __future__ import annotations

import logging
import warnings

from polarism.compute_engine import compute_engine
from polarism.results.result_node import ResultNode
from polarism.results.visitors.result_visitor import ResultVisitor


class ResultsManager:
    """Send result nodes to each registered visitor.

        Visitors that declare ``data_location = "device"`` receive backend-native
        arrays without a CPU conversion.  Each node is computed at most once per
        :meth:`step` call regardless of how many visitors request it.

        When a node is only requested by device visitors, the scalar reduction
        (``reduce_dim_fn``) is skipped so GPU stream synchronisation is avoided.
        Nodes also needed by CPU visitors always compute both field and reduction.

        Optional visitors are disabled after their own visit failure or a
        failure in an observable that only they need. Storage and other
        required visitors keep observable failures fatal. Visitors that expose
        an ``abort(exc)`` method have it called before being disabled.

    Attributes
    ----------
    nodes : list[ResultNode]
        Registered observable descriptors dispatched to visitors.
    visitors : list[ResultVisitor]
        Consumers registered for result dispatch."""

    def __init__(self):
        """Initialize public state and configure result processing."""
        self.nodes: list[ResultNode] = []
        self.visitors: list[ResultVisitor] = []
        self._disabled_visitor_ids: set[int] = set()

    def add_visitor(self, visitor: ResultVisitor) -> None:
        """Register a result visitor.

        Parameters
        ----------
        visitor : ResultVisitor
            ResultVisitor; consumer of saved or live result values."""
        validate_sources = getattr(visitor, "validate_sources", None)
        if callable(validate_sources):
            validate_sources(self.nodes)
        self.visitors.append(visitor)

    def step(self, t: float, visitors: list[ResultVisitor] | None = None, **context) -> None:
        """Compute needed nodes once and dispatch to all visitors.

        Parameters
        ----------
        t : float
            float; simulation time in ps.
        visitors : list[ResultVisitor] or None
            Registered visitors due on this tick; None selects all visitors.
        context : mapping
            simulation context passed to the observable, including state and grid when needed."""
        selected = self.visitors if visitors is None else visitors
        registered_ids = {id(v) for v in self.visitors}
        active = [v for v in selected if id(v) in registered_ids and id(v) not in self._disabled_visitor_ids]

        needed_device: set[str] = set()
        needed_cpu: set[str] = set()
        dependencies: dict[str, list[ResultVisitor]] = {}
        for visitor in active:
            ns = visitor.needs(self.nodes)
            for name in ns:
                dependencies.setdefault(name, []).append(visitor)
            if getattr(visitor, "data_location", "cpu") == "device":
                needed_device |= ns
            else:
                needed_cpu |= ns

        device_cache: dict[str, tuple] = {}
        cpu_cache: dict[str, tuple] = {}

        def disable_optional(visitor: ResultVisitor, exc: Exception) -> None:
            warnings.warn(
                f"ResultsManager: optional visitor {type(visitor).__name__} "
                f"failed at t={t:.3f}; disabling it. Error: {exc}",
                UserWarning, stacklevel=2,
            )
            logging.getLogger(__name__).error(
                "ResultsManager: optional visitor %s raised at t=%.3f; disabling it. Error: %s",
                type(visitor).__name__, t, exc, exc_info=True,
            )
            abort = getattr(visitor, "abort", None)
            if callable(abort):
                try:
                    abort(exc)
                except Exception:
                    pass
            self._disabled_visitor_ids.add(id(visitor))

        def handle_failure(name: str, exc: Exception, *, cpu_only: bool = False) -> None:
            affected = [visitor for visitor in dependencies.get(name, [])
                        if id(visitor) not in self._disabled_visitor_ids and
                        (not cpu_only or getattr(visitor, "data_location", "cpu") != "device")]
            if any(getattr(visitor, "fatal_on_error", True) for visitor in affected):
                raise exc
            for visitor in affected:
                disable_optional(visitor, exc)

        for node in self.nodes:
            if node.name not in needed_device and node.name not in needed_cpu:
                continue
            needed_now = [visitor for visitor in dependencies[node.name]
                          if id(visitor) not in self._disabled_visitor_ids]
            if not needed_now:
                continue
            cpu_needed_now = any(getattr(visitor, "data_location", "cpu") != "device"
                                 for visitor in needed_now)
            try:
                field_dev = node.compute_field_device(**context)
            except Exception as exc:
                handle_failure(node.name, exc)
                continue
            reduced_dev = None
            if cpu_needed_now:
                try:
                    reduced_dev = node.reduce_dim_fn(field_dev)
                except Exception as exc:
                    handle_failure(node.name, exc, cpu_only=True)
            device_cache[node.name] = (field_dev, reduced_dev)
            if cpu_needed_now and any(
                id(visitor) not in self._disabled_visitor_ids and
                getattr(visitor, "data_location", "cpu") != "device"
                for visitor in dependencies[node.name]
            ):
                try:
                    cpu_cache[node.name] = (
                        compute_engine.to_cpu(field_dev), compute_engine.to_cpu(reduced_dev)
                    )
                except Exception as exc:
                    handle_failure(node.name, exc, cpu_only=True)

        for visitor in active:
            if id(visitor) in self._disabled_visitor_ids:
                continue
            loc = getattr(visitor, "data_location", "cpu")
            cache = device_cache if loc == "device" else cpu_cache
            try:
                visitor.visit_all(self.nodes, t=t, cached=cache, **context)
            except Exception as exc:
                if getattr(visitor, "fatal_on_error", True):
                    raise
                disable_optional(visitor, exc)
