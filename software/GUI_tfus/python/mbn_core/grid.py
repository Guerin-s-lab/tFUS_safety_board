"""Computation grid of mSOUND (port of mSOUNDv03/set_grid.m, 3D case only)."""

import numpy as np


def _make_dim(delta, count):
    """Return (positions, wavenumbers, absorbing-layer ramp) of one axis, as set_grid.makeDim."""
    index = np.arange(count, dtype=float)
    if count % 2:
        pos = (index - (count - 1) / 2.0) * delta
        k_index = index - (count - 1) / 2.0
        half = int(np.ceil(count / 2.0))
        ramp = np.concatenate([np.arange(1, half), np.arange(half, 0, -1)])
    else:
        pos = (index - count / 2.0) * delta
        k_index = index - count / 2.0
        ramp = np.concatenate([np.arange(1, count // 2 + 1), np.arange(count // 2, 0, -1)])
    return pos, k_index * 2 * np.pi / (count * delta), ramp.astype(float)


class MGrid:
    """3D grid: x/y centred on 0, z from 0, with the spectral axes of the angular-spectrum solver."""

    def __init__(self, dx, x_length, dy, y_length, dz, z_length):
        """Build the grid from steps and lengths (same arguments as set_grid(0, 0, dx, Lx, dy, Ly, dz, Lz))."""
        self.dx, self.dy, self.dz = dx, dy, dz
        self.x_length, self.y_length, self.z_length = x_length, y_length, z_length
        self.num_x = int(round(x_length / dx))
        self.num_y = int(round(y_length / dy))
        self.num_z = int(round(z_length / dz)) + 1
        self.x, self.kx, self.abx_vec = _make_dim(dx, self.num_x)
        self.y, self.ky, self.aby_vec = _make_dim(dy, self.num_y)
        self.z = np.arange(self.num_z) * dz

    @property
    def shape(self):
        """Grid shape (nx, ny, nz)."""
        return self.num_x, self.num_y, self.num_z

    def to_dict(self):
        """Plain dictionary used when writing mSOUND_inputs.mat."""
        return {name: getattr(self, name) for name in (
            "num_x", "num_y", "num_z", "dx", "dy", "dz", "x_length", "y_length", "z_length",
            "x", "y", "z", "kx", "ky", "abx_vec", "aby_vec")}
