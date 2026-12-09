"""Rotations and affine trilinear resampling (port of compute_rot_matrix.m and interpAffineGrid_MEX.cpp)."""

import numba
import numpy as np


def compute_rot_matrix(dir1, dir2):
    """3x3 rotation matrix R with R @ dir1 = dir2 (both normalised), minimal rotation."""
    a = np.asarray(dir1, float).ravel()
    b = np.asarray(dir2, float).ravel()
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    if np.linalg.norm(a - b) < 1e-6:
        return np.eye(3)
    axis = np.cross(a, b)
    s = np.linalg.norm(axis)
    c = float(a @ b)
    if s < 1e-12:  # opposite vectors: turn by pi around any perpendicular axis
        helper = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
        axis = np.cross(a, helper)
        axis /= np.linalg.norm(axis)
        s, c = 0.0, -1.0
    else:
        axis = axis / s
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rot = np.eye(3) + s * k + (1 - c) * (k @ k)
    if np.linalg.norm(rot @ a - b) > 1e-5:
        raise ValueError("Incorrect rotation calculation!")
    return rot


@numba.njit(cache=True, parallel=True, fastmath=False)
def _interp(x0, y0, z0, lx, ly, lz, data, x2, y2, z2, rot, out):
    """Trilinear interpolation kernel, same arithmetic and boundary rule as the C++ MEX."""
    nx, ny, nz = data.shape
    nx2, ny2, nz2 = x2.shape[0], y2.shape[0], z2.shape[0]
    for ii in numba.prange(nx2):
        for jj in range(ny2):
            for kk in range(nz2):
                tx = rot[0, 0] * x2[ii] + rot[0, 1] * y2[jj] + rot[0, 2] * z2[kk] + rot[0, 3]
                ty = rot[1, 0] * x2[ii] + rot[1, 1] * y2[jj] + rot[1, 2] * z2[kk] + rot[1, 3]
                tz = rot[2, 0] * x2[ii] + rot[2, 1] * y2[jj] + rot[2, 2] * z2[kk] + rot[2, 3]
                fi = (tx - x0) / lx * (nx - 1)
                fj = (ty - y0) / ly * (ny - 1)
                fk = (tz - z0) / lz * (nz - 1)
                i = int(fi)
                j = int(fj)
                k = int(fk)
                if i >= 0 and i < nx - 1 and j >= 0 and j < ny - 1 and k >= 0 and k < nz - 1:
                    dx = fi - i
                    dy = fj - j
                    dz = fk - k
                    out[ii, jj, kk] = (
                        data[i, j, k] * (1 - dx) * (1 - dy) * (1 - dz)
                        + data[i + 1, j, k] * dx * (1 - dy) * (1 - dz)
                        + data[i, j + 1, k] * (1 - dx) * dy * (1 - dz)
                        + data[i, j, k + 1] * (1 - dx) * (1 - dy) * dz
                        + data[i + 1, j + 1, k] * dx * dy * (1 - dz)
                        + data[i + 1, j, k + 1] * dx * (1 - dy) * dz
                        + data[i, j + 1, k + 1] * (1 - dx) * dy * dz
                        + data[i + 1, j + 1, k + 1] * dx * dy * dz
                    )


def interp_affine_grid(x, y, z, data, x2, y2, z2, rot4):
    """Resample `data` (indexed [ix, iy, iz] on axes x, y, z) on the grid (x2, y2, z2) mapped through `rot4`.

    Points of the new grid are moved by the 4x4 matrix into the frame of `data`; points falling outside
    stay 0. Returns an array of shape (len(x2), len(y2), len(z2)).
    """
    x, y, z = (np.ascontiguousarray(v, dtype=np.float64) for v in (x, y, z))
    x2, y2, z2 = (np.ascontiguousarray(v, dtype=np.float64) for v in (x2, y2, z2))
    data = np.ascontiguousarray(data, dtype=np.float64)
    out = np.zeros((x2.size, y2.size, z2.size))
    _interp(x[0], y[0], z[0], x[-1] - x[0], y[-1] - y[0], z[-1] - z[0], data, x2, y2, z2,
            np.ascontiguousarray(rot4, dtype=np.float64), out)
    return out
