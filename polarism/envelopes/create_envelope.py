"""Build a host-only scalar time function from an envelope spec."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable

from polarism.envelopes.envelope_registry import available_envelopes


@dataclass(frozen=True)
class Envelope:
    """Wrap a scalar time function and its time-dependence marker.

    Attributes
    ----------
    function : callable
        Function of time in ps returning a dimensionless scalar.
    time_independent : bool
        Whether the function is constant in time; default False.
    """
    function: Callable[[float], float]
    time_independent: bool = False

    def __call__(self, t: float) -> float:
        """Evaluate the wrapped scalar function.

        Parameters
        ----------
        t : float
            Evaluation time in ps.

        Returns
        -------
        float
            Dimensionless envelope multiplier.
        """
        return float(self.function(t))


def create_envelope(spec: dict) -> Envelope:
    """Build a validated registered temporal multiplier.

    Parameters
    ----------
    spec : dict
        Mapping with string type and keys accepted by that envelope factory.
        Times in built-in specs are measured in ps.

    Returns
    -------
    Envelope
        Callable dimensionless time multiplier and static-time marker.

    Raises
    ------
    ValueError
        If type or keys are invalid or the factory returns a non-callable;
        factory validation errors propagate.
    """
    if not isinstance(spec, dict) or not isinstance(spec.get("type"), str):
        raise ValueError("envelope.type is required and must be a string")
    factory = available_envelopes.lookup(spec["type"])
    unknown = set(spec) - {"type"} - set(factory.params)
    if unknown:
        raise ValueError(f"Unknown envelope key(s): {sorted(unknown)}")
    function = factory(spec)
    if not callable(function):
        raise ValueError("Envelope factory must return a callable")
    return Envelope(function, bool(getattr(function, "time_independent", False)))
