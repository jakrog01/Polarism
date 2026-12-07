"""Check vectorized pulse coefficients against independent scalar calls."""

from __future__ import annotations

import numpy as np

from polarism.compute_engine import compute_engine
from polarism.config.simulation_parameters import LaserParameters
from polarism.laser.pulse_gaussian import PulseGaussian


def test_batch_matches_scalar_with_mixed_pulses_delays_and_phase() -> None:
    """Compare overlapping, separated, delayed, finite, and unlimited trains."""
    compute_engine.xp = np
    x = np.linspace(-2.0, 2.0, 17)
    y = np.zeros_like(x)
    settings = [
        dict(
            power_definition="pulse_energy", P0=0.7, Pmax=1.4,
            sigma_time=0.13, pulse_separation=0.08, cutoff_sigma=3.0,
            n_pulses=5, delay=0.17,
        ),
        dict(
            power_definition="peak_amplitude", P0=1.2, Pmax=2.0,
            sigma_time=0.05, pulse_separation=0.6, cutoff_sigma=2.0,
            n_pulses=3, delay=0.0,
        ),
        dict(
            power_definition="pulse_energy", P0=0.5, Pmax=0.9,
            sigma_time=0.09, pulse_separation=0.18, cutoff_sigma=2.5,
            n_pulses=0, delay=0.31,
        ),
    ]
    lasers = [PulseGaussian(LaserParameters(
        laser_type="pulse-gaussian", sigma_space=0.8, **setting,
    ), x, y) for setting in settings]
    times = np.unique(np.concatenate((
        np.linspace(-0.1, 2.5, 1001),
        np.asarray([
            laser.delay + laser.phase + index * laser.pulse_separation
            + edge * laser.cutoff_sigma * laser.sigma_time
            for laser in lasers for index in range(4) for edge in (-1, 0, 1)
        ]),
    )))
    actual = PulseGaussian.batch_power_coefficient(lasers, times)
    expected = np.asarray([[laser.power_coefficient(float(t)) for laser in lasers]
                           for t in times])
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
    assert actual.shape == (len(times), len(lasers))


def test_batch_accepts_empty_laser_sequence() -> None:
    """Return a correctly shaped empty coefficient matrix."""
    actual = PulseGaussian.batch_power_coefficient([], np.asarray([0.0, 1.0]))
    assert actual.shape == (2, 0)
