"""Render the README animation: a ring-shaped pump trapping vortices.

Runs on a CUDA GPU and writes docs/assets/readme/ring_vortices.{webp,png}.
"""
from pathlib import Path

import cupy as cp
import numpy as np
from matplotlib import colormaps
from PIL import Image

import polarism as ps
from polarism.compute_engine import compute_engine
from polarism.laser import register_laser
from polarism.laser.abstract_laser import AbstractLaser

OUT = Path(__file__).resolve().parent.parent / "docs" / "assets" / "readme"
FRAME_EVERY = 100
FIRST_FRAME = 60
N_FRAMES = 180
CROP = 0.62
PANEL = 300
GAP = 8
BACKGROUND = (13, 17, 23)


@register_laser("ring")
class RingLaser(AbstractLaser):
    """Produce a continuous Gaussian annular reservoir pump.

    Attributes
    ----------
    radius : float
        Ring radius in um from laser.extra["ring_radius"].
    width : float
        Radial Gaussian width in um from laser.sigma_space.
    """

    def __init__(self, laser_config, X, Y, precision="double"):
        """Prepare the annulus and reject nonpositive radius.

        Parameters
        ----------
        laser_config : LaserParameters
            Pump config with ring_radius and sigma_space in um, P0 in
            reservoir density per ps.
        X : ndarray
            x coordinates in um, shape (ny, nx).
        Y : ndarray
            y coordinates in um, shape (ny, nx).
        precision : str, default "double"
            "single" or "double" backend precision.

        Raises
        ------
        ValueError
            If ring_radius is nonpositive.
        """
        super().__init__(laser_config, X, Y, precision)
        self.radius = float(laser_config.extra["ring_radius"])
        if not np.isfinite(self.radius) or self.radius <= 0.0:
            raise ValueError(f"ring_radius must be finite and positive, got {self.radius}")
        self.width = laser_config.sigma_space
        if not np.isfinite(self.width) or self.width <= 0.0:
            raise ValueError(f"sigma_space must be finite and positive, got {self.width}")
        self._finalize_spatial_envelope(X, Y)

    def _amplitude(self, t):
        """Return the continuous pump amplitude in density per ps."""
        return self.P0

    def _P_space(self, X, Y):
        """Return the dimensionless Gaussian ring envelope."""
        distance = self.xp.sqrt((X - self.x0) ** 2 + (Y - self.y0) ** 2)
        return self.xp.exp(-0.5 * ((distance - self.radius) / self.width) ** 2)

    def _P_time(self, t):
        """Return the continuous time envelope."""
        return 1.0


def make_config():
    """Build the seeded GPU setup used by the README movie.

    Returns
    -------
    Config
        Periodic 256-by-256 mesh spanning 100 um per axis with a
        continuous annular pump and 0.05 ps time step.
    """
    cfg = ps.Config()
    cfg.grid.nx = cfg.grid.ny = 256
    cfg.grid.lx = cfg.grid.ly = 100.0
    cfg.grid.grid_type = "periodic"
    cfg.reservoir.reservoir_type = "single"
    cfg.laser.mode = "single"
    cfg.laser.laser_type = "ring"
    cfg.laser.extra = {"ring_radius": 20.0}
    cfg.laser.P0 = 0.1
    cfg.laser.sigma_space = 4.0
    cfg.noise.initial = "complex_gaussian_zero_mean"
    cfg.noise.seed = 5
    cfg.solver.method = "ifrk-fft-cuda"
    cfg.solver.precision = "single"
    cfg.solver.dt = 0.05
    cfg.compute_engine.use_gpu = True
    return cfg


def colorize(values, cmap, lo, hi):
    """Map a scalar image into a resized RGB panel.

    Parameters
    ----------
    values : ndarray
        Two-dimensional scalar image; density in 1/um^2 or phase in radians.
    cmap : str
        Matplotlib colormap name, such as "inferno" or "twilight".
    lo : float
        Lower colormap bound in the values' units.
    hi : float
        Upper colormap bound in the values' units.

    Returns
    -------
    PIL.Image.Image
        RGB image of shape (PANEL, PANEL) pixels.
    """
    rgba = colormaps[cmap]((values - lo) / (hi - lo), bytes=True)
    return Image.fromarray(rgba[..., :3]).resize((PANEL, PANEL), Image.BICUBIC)


def render(psi):
    """Render cropped density and global-phase-aligned phase panels.

    Parameters
    ----------
    psi : ndarray
        Square complex real-space field of shape (n, n), in
        sqrt(1/um^2).

    Returns
    -------
    PIL.Image.Image
        Two-panel RGB frame of size (2*PANEL+GAP, PANEL) pixels.
    """
    n = psi.shape[0]
    a = int(n * (1 - CROP) / 2)
    psi = psi[a:n - a, a:n - a]
    psi = psi * np.exp(-1j * np.angle(psi.sum()))
    density = np.abs(psi) ** 2
    frame = Image.new("RGB", (2 * PANEL + GAP, PANEL), BACKGROUND)
    frame.paste(colorize(density, "inferno", 0.0, density.max()), (0, 0))
    frame.paste(colorize(np.angle(psi), "twilight", -np.pi, np.pi), (PANEL + GAP, 0))
    return frame


def main():
    """Advance a GPU ring-pumped field and save README PNG and WebP media.

    Frames are taken after a warm-up period every FRAME_EVERY solver
    steps, then rendered as density and phase panels.
    """
    cfg = make_config()
    compute_engine.configure(cfg.compute_engine)
    sim = ps.SimulationController(cfg)
    frames = []
    for i in range(FIRST_FRAME + N_FRAMES):
        sim.solver.advance(sim.model, sim.state, FRAME_EVERY)
        if i >= FIRST_FRAME:
            frames.append(render(cp.asnumpy(sim.state.psi)))

    OUT.mkdir(parents=True, exist_ok=True)
    frames[-1].save(OUT / "ring_vortices.png", optimize=True)
    frames[0].save(OUT / "ring_vortices.webp", save_all=True, append_images=frames[1:],
                   duration=50, loop=0, quality=80)


if __name__ == "__main__":
    main()
