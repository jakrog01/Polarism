"""Open registry of dispersion relations for scalar and spinor fields."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import ClassVar

from polarism.registry import Registry
from polarism.compute_engine import compute_engine

available_dispersions: Registry[type["Dispersion"]] = Registry("dispersion")


def register_dispersion(name: str) -> Callable[[type["Dispersion"]], type["Dispersion"]]:
    """Build a decorator for a named spectral dispersion implementation.

    Parameters
    ----------
    name : str
        Unique registry key assigned to the decorated class's ``kind``.

    Returns
    -------
    callable
        Class decorator that registers and returns the dispersion class.
    """
    def decorator(component):
        """Register ``component`` and record its name."""
        component.kind = name
        return available_dispersions.register(name)(component)

    return decorator


class Dispersion(ABC):
    """Provide spectral kinetic energies on a periodic FFT grid.

    Attributes
    ----------
    kind : str
        Registry key set when the subclass is registered.
    """

    kind: ClassVar[str]

    @abstractmethod
    def energy(self, grid, physics):
        """Define the scalar kinetic energy sampled at the grid wavevectors.

        Subclasses must supply real energies broadcastable to the field's
        spatial axes; the default parabolic relation is hbar² k² / (2 m).

        Parameters
        ----------
        grid : Grid
            FFT grid with spatial shape and wavevectors in 1/um.
        physics : BatchPhysics
            Physics parameters, including hbar in meV ps and mass.

        Returns
        -------
        array_like
            Real energy in meV, broadcastable to ``(batch, component, *space)``.

        Raises
        ------
        NotImplementedError
            If a subclass does not implement this contract.
        """
        raise NotImplementedError

    def matrix(self, grid, physics, components):
        """Assemble the scalar or spinor Fourier-space Hamiltonian.

        For two components the diagonal entries are E(k) ± zeeman/2;
        the upper coupling is beta (kx - i ky)² and the lower its conjugate.

        Parameters
        ----------
        grid : Grid
            One- or two-dimensional FFT grid with wavevectors in 1/um.
        physics : BatchPhysics
            Batched hbar, mass, Zeeman splitting and TE-TM coefficient.
        components : int
            Field component count, either 1 or 2.

        Returns
        -------
        ndarray
            Hamiltonian in meV with axes ``(batch, C, C, *space)``.

        Raises
        ------
        ValueError
            If ``components`` is neither 1 nor 2.
        """
        if components not in (1, 2):
            raise ValueError("components must be 1 or 2")
        xp = compute_engine.xp
        energy = self.energy(grid, physics)
        energy = xp.asarray(energy)
        if energy.ndim == grid.ndim + 2:
            if energy.shape[1] != 1:
                raise ValueError("dispersion energy must have one component axis")
            energy = energy[:, 0]
        while energy.ndim < grid.ndim + 1:
            energy = energy[None]
        if energy.ndim != grid.ndim + 1:
            raise ValueError("dispersion energy has too many axes")
        members = getattr(physics, "members", energy.shape[0])
        if energy.shape[0] not in (1, members):
            raise ValueError("dispersion energy batch axis does not match physics members")
        energy = xp.broadcast_to(energy, (members, *grid.shape))
        if components == 1:
            return energy[:, None, None]

        zeeman = physics.get("zeeman") / 2
        beta = physics.get("te_tm")
        if hasattr(zeeman, "ndim") and zeeman.ndim:
            zeeman = zeeman[:, 0]
        if hasattr(beta, "ndim") and beta.ndim:
            beta = beta[:, 0]
        ky = grid.KY if grid.ndim == 2 else 0
        coupling = beta * (grid.KX - 1j * ky) ** 2
        upper, lower, diagonal_plus, diagonal_minus = xp.broadcast_arrays(
            coupling, xp.conj(coupling), energy + zeeman, energy - zeeman
        )
        return xp.stack((xp.stack((diagonal_plus, upper), axis=1),
                         xp.stack((lower, diagonal_minus), axis=1)), axis=1)


def spinor_matrix_exponential(matrix, hbar, dt, xp):
    """Evaluate the exact two-component spectral propagator.

    Uses the traceless 2×2 identity to compute exp(-i H dt / hbar),
    including its continuous zero-splitting limit via ``sinc``.

    Parameters
    ----------
    matrix : ndarray
        Hamiltonian in meV, axes ``(batch, 2, 2, *space)``.
    hbar : float or ndarray
        Reduced Planck constant in meV ps, optionally batched.
    dt : float
        Propagation interval in ps.
    xp : module
        NumPy or CuPy array backend.

    Returns
    -------
    ndarray
        Dimensionless propagator with matrix axes matching ``matrix``.
    """
    if hasattr(hbar, "ndim") and hbar.ndim:
        hbar = hbar[:, 0]
    epsilon = (matrix[:, 0, 0] + matrix[:, 1, 1]) / 2
    z = (matrix[:, 0, 0] - matrix[:, 1, 1]) / 2
    upper = matrix[:, 0, 1]
    lower = matrix[:, 1, 0]
    omega = xp.sqrt(z * z + upper * lower)
    tau = dt / hbar
    theta = omega * tau
    phase = xp.exp(-1j * epsilon * tau)
    cosine = xp.cos(theta)
    sine_over_omega = tau * xp.sinc(theta / xp.pi)
    diagonal_plus = phase * (cosine - 1j * sine_over_omega * z)
    diagonal_minus = phase * (cosine + 1j * sine_over_omega * z)
    return xp.stack((xp.stack((diagonal_plus, -1j * phase * sine_over_omega * upper), axis=1),
                     xp.stack((-1j * phase * sine_over_omega * lower, diagonal_minus), axis=1)), axis=1)


def apply_spinor_matrix(matrix, field, xp):
    """Multiply each two-component Fourier-space field by its matrix.

    Parameters
    ----------
    matrix : ndarray
        Matrix with axes ``(batch, 2, 2, *space)``.
    field : ndarray
        Field with axes ``(batch, 2, *space)``; units pass through the product.
    xp : module
        NumPy or CuPy array backend.

    Returns
    -------
    ndarray
        Transformed field with axes and units matching ``field`` when the
        matrix is dimensionless.
    """
    return xp.stack((matrix[:, 0, 0] * field[:, 0] + matrix[:, 0, 1] * field[:, 1],
                     matrix[:, 1, 0] * field[:, 0] + matrix[:, 1, 1] * field[:, 1]), axis=1)


@register_dispersion("parabolic")
class ParabolicDispersion(Dispersion):
    """Use the isotropic parabolic relation E(k) = hbar² k² / (2 m_eff)."""

    def energy(self, grid, physics):
        """Evaluate the positive parabolic kinetic energy at FFT modes.

        Parameters
        ----------
        grid : Grid
            FFT grid whose ``k_squared`` is in 1/um².
        physics : BatchPhysics
            Batched hbar in meV ps and effective mass in compatible units.

        Returns
        -------
        ndarray
            Energy hbar² k² / (2 m_eff) in meV, broadcastable to the field.
        """
        return physics.get("hbar") ** 2 * grid.k_squared / (2 * physics.get("m_eff"))
