"""Callable total pump field with optional separable laser terms."""
from __future__ import annotations

import numpy as np

from polarism.compute_engine import compute_engine
from polarism.config.dtype_utils import real_dtype
from polarism.laser.abstract_laser import AbstractLaser
from polarism.laser.continuous_exp import ContinuousExponentialPump
from polarism.laser.continuous_exp_length import ContinuousExponentialLengthPump
from polarism.laser.continuous_gaussian import ContinuousGaussian
from polarism.laser.pulse_gaussian import PulseGaussian
from polarism.laser.uniform_laser import UniformLaser


def _scalar_settings(laser):
    return {key: value for key, value in vars(laser).items()
            if isinstance(value, (str, int, float, bool, type(None)))}


_BATCH_COEFFICIENT_TYPES = frozenset({
    ContinuousExponentialPump, ContinuousExponentialLengthPump,
    ContinuousGaussian, PulseGaussian, UniformLaser,
})


def evaluate_pump(pump, t):
    """Evaluate a vector coefficient with its member axis when present.

    Parameters
    ----------
    pump : object
        Pump field or callable, as required by the caller.
    t : object
        Evaluation time in ps.

    Returns
    -------
    array_like
        Total pump field with spatial axes and optional member axis."""
    if isinstance(pump, (PumpField, BatchedPumpField)):
        return pump(t)
    terms = pump.separable_terms() if hasattr(pump, "separable_terms") else None
    if terms is None and hasattr(pump, "separable_term"):
        term = pump.separable_term()
        terms = (term,) if term is not None else None
    if terms:
        coefficients = [coefficient(t) for _, coefficient in terms]
        if any(np.ndim(value) != 0 for value in coefficients):
            result = 0
            for (envelope, _), value in zip(terms, coefficients):
                xp = compute_engine.xp
                vector = xp.asarray(value)
                if vector.ndim:
                    ndim = getattr(getattr(pump, "grid", None), "ndim", 2)
                    vector = vector.reshape((-1, 1, *(1,) * ndim))
                result = result + envelope * vector
            return result
    return pump(t)


class PumpField:
    """Sum configured laser fields on a common grid.

    Attributes
    ----------
    lasers : sequence[AbstractLaser]
        Lasers contributing to the pump.
    grid : SimulationGrid
        Grid on which each laser is evaluated.
    precision : str
        Floating precision used for an empty pump.
    """

    def __init__(self, lasers, grid, precision: str):
        """Store lasers and the grid used for each pump evaluation.

        Parameters
        ----------
        lasers : object
            Laser sequence, one per coefficient column.
        grid : object
            Simulation grid with spatial axes (nx,) or (ny, nx), coordinates in um.
        precision : str
            Floating precision, single or double."""
        self.lasers = lasers
        self.grid = grid
        self.precision = precision
        self.xp = compute_engine.xp

    def __call__(self, t: float):
        """Sum laser fields at time t, evaluating each coefficient once."""
        lasers = self.lasers
        X = self.grid.X
        Y = self.xp.zeros_like(X) if self.grid.ndim == 1 else self.grid.Y
        terms = self.separable_terms()
        if terms:
            coefficients = [coefficient(t) for _, coefficient in terms]
            vector_coefficients = any(np.ndim(value) != 0 for value in coefficients)
            total = None
            for laser, (envelope, _), value in zip(lasers, terms, coefficients):
                if not vector_coefficients and value == 0:
                    component = laser._zero_power
                else:
                    coefficient = self.xp.asarray(value, dtype=real_dtype(self.xp, self.precision))
                    if coefficient.ndim:
                        coefficient = coefficient.reshape((-1, 1, *(1,) * self.grid.ndim))
                    component = envelope * coefficient
                if not vector_coefficients:
                    laser.P = component
                total = component if total is None else total + component
            return total
        if not lasers:
            return self.xp.zeros(X.shape, dtype=real_dtype(self.xp, self.precision))
        first = lasers[0].get_power(X, Y, t)
        if len(lasers) == 1:
            return first
        total = first + lasers[1].get_power(X, Y, t)
        for laser in lasers[2:]:
            total += laser.get_power(X, Y, t)
        return total

    def separable_term(self):
        """Return (envelope, coefficient function) for one standard laser.

        Returns
        -------
        tuple or None
            Spatial envelope and coefficient callable, or None."""
        if len(self.lasers) != 1:
            return None
        laser = self.lasers[0]
        if (type(laser).get_power is AbstractLaser.get_power
                and hasattr(laser, "_spatial_envelope")):
            return laser._spatial_envelope, laser.power_coefficient
        return None

    def separable_terms(self):
        """Return every standard laser's (envelope, coefficient), or None if any differs.

        Returns
        -------
        list[tuple] or None
            Envelope/coefficient pairs, or None if unsupported."""
        terms = []
        for laser in self.lasers:
            if (type(laser).get_power is not AbstractLaser.get_power
                    or not hasattr(laser, "_spatial_envelope")):
                return None
            terms.append((laser._spatial_envelope, laser.power_coefficient))
        return terms


class BatchedPumpField:
    """Combine matching laser slots across batch members.

    A laser overriding get_power uses per-member evaluation.

    Attributes
    ----------
    member_lasers : sequence[sequence[AbstractLaser]]
        Laser lists ordered by batch member.
    lasers : sequence[AbstractLaser]
        First member's laser list.
    grid : SimulationGrid
        Shared spatial grid.
    last_components : list
        Most recent slot contributions when capture_components is enabled.
    capture_components : bool
        Whether to retain per-slot contributions.
    """

    def __init__(self, member_lasers, grid, precision):
        """Cache compatible laser slots across batch members.

        Parameters
        ----------
        member_lasers : sequence[sequence[AbstractLaser]]
            One laser sequence per member; matching slots permit separable terms.
        grid : SimulationGrid
            Grid with spatial shape (nx,) or (ny, nx), coordinates in um.
        precision : str
            Floating precision, single or double.
        """
        self.member_lasers = member_lasers
        self.lasers = member_lasers[0]
        self.grid = grid
        self.precision = precision
        self.xp = compute_engine.xp
        self._terms = self._build_terms()
        self.last_components = []
        self.capture_components = False

    def _build_terms(self):
        if len({len(lasers) for lasers in self.member_lasers}) != 1:
            return None
        terms = []
        for slot in zip(*self.member_lasers):
            if any(type(laser).get_power is not AbstractLaser.get_power
                   or not hasattr(laser, "_spatial_envelope") for laser in slot):
                return None
            envelopes = [laser._spatial_envelope for laser in slot]
            shared = all(bool(self.xp.array_equal(envelopes[0], item)) for item in envelopes[1:])
            envelope = envelopes[0] if shared else self.xp.stack(envelopes)[:, None]
            if all(laser is slot[0] for laser in slot[1:]) or (
                    type(slot[0]) in _BATCH_COEFFICIENT_TYPES
                    and all(type(laser) is type(slot[0])
                            and _scalar_settings(laser) == _scalar_settings(slot[0])
                            for laser in slot[1:])):
                coefficient = slot[0].power_coefficient
            else:
                def coefficient(t, slot=slot, dtype=envelope.dtype):
                    if self.xp is not np and type(slot[0]) in _BATCH_COEFFICIENT_TYPES and all(type(laser) is type(slot[0]) for laser in slot):
                        return type(slot[0]).batch_power_coefficient(slot, [t])[0].astype(dtype)
                    return np.asarray([laser.power_coefficient(t) for laser in slot], dtype=dtype)
            terms.append((envelope, coefficient))
        return terms

    def separable_terms(self):
        """Expose cached spatial envelopes and time coefficients.

        Returns
        -------
        list[tuple] or None
            One (envelope, coefficient callable) pair per laser slot, or
            None when member lasers cannot share separable evaluation.
        """
        return self._terms

    def __call__(self, t):
        """Evaluate the pump of every member, including non-separable plugin lasers.

        Parameters
        ----------
        t : float
            Time in ps.

        Returns
        -------
        array_like
            Pump of shape ``(member, 1, *space)`` in the units of the laser
            power. When no member has a laser the result is an all-zero array
            of the real dtype selected by ``precision``.
        """
        if self._terms is not None:
            if not self._terms:
                self.last_components = []
                return self.xp.zeros(
                    (len(self.member_lasers), 1, *self.grid.X.shape),
                    dtype=real_dtype(self.xp, self.precision),
                )
            total = 0
            components = [] if self.capture_components else None
            shape = (len(self.member_lasers), 1, *self.grid.X.shape)
            for envelope, coefficient in self._terms:
                value = self.xp.asarray(coefficient(t), dtype=real_dtype(self.xp, self.precision))
                if value.ndim:
                    value = value.reshape((-1, 1, *(1,) * self.grid.ndim))
                component = envelope * value
                if component.shape != shape:
                    component = self.xp.broadcast_to(component, shape)
                if components is not None:
                    components.append(component)
                total = total + component
            if components is not None:
                self.last_components = components
            return total
        return self.xp.stack([PumpField(lasers, self.grid, self.precision)(t)
                              for lasers in self.member_lasers])[:, None]
