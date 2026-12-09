"""Simulation set-up and single-position solver (ports of the set-up part of RunButtonPushed and of
Library/GUI_solve_single_transd.m)."""

from dataclasses import dataclass

import numpy as np

from . import ALPHA_BONE, ALPHA_BRAIN, C_BONE, C_BRAIN, RHO_BONE, RHO_BRAIN
from .affine import compute_rot_matrix, interp_affine_grid
from .grid import MGrid
from .msound import forward3d
from .transducer import source_analytic, source_rayleigh_sommerfeld


@dataclass
class SimSetup:
    """Everything the per-position solver needs besides the head volume."""

    mgrid: MGrid
    source_p: np.ndarray
    freq: float
    focus: float
    radius: float
    c0: float = C_BRAIN
    rho0: float = RHO_BRAIN
    ca0: float = 1.0
    nrl_gamma: float = 0.1
    nrl_alpha: float = 0.3


def make_setup(transd_params, accurate_source=True, progress=None):
    """Build the mSOUND grid and the source plane from [focal distance mm, aperture diameter mm, distance
    to scalp mm, frequency kHz] (precalc_GUI.RunButtonPushed)."""
    focus = transd_params[0] / 1000.0
    radius = transd_params[1] / 2 / 1000.0
    freq = transd_params[3] * 1000.0
    lx = 2 * radius * 1.3
    wavelength = C_BRAIN / freq
    res = wavelength / 5
    nx = int(np.ceil(lx / res))
    if nx % 2 == 0:
        nx += 1  # odd number of transverse pixels
    res = lx / nx
    lz = 2 * focus
    nz = int(np.ceil(lz / res))
    lz = nz * res  # same resolution in XY and Z
    xf = np.linspace(-(lx - res) / 2, (lx - res) / 2, nx)
    zf = np.linspace(0, lz - res, nz)
    dx = xf[1] - xf[0]
    dz = zf[1] - zf[0]
    x_length = xf[-1] - xf[0] + dx
    z_length = zf[-1] - zf[0] + dz
    mgrid = MGrid(dx, x_length, dx, x_length, dz, z_length)
    if accurate_source:
        source = source_rayleigh_sommerfeld(mgrid, focus, radius, C_BRAIN, RHO_BRAIN, freq)
    else:
        source = source_analytic(mgrid, focus, radius, C_BRAIN, freq)
    return SimSetup(mgrid=mgrid, source_p=source, freq=freq, focus=focus, radius=radius)


def solve_single_transducer(centre, normal, x, y, z, poro, setup, progress=None):
    """Beam intensity for one transducer position, on the global grid.

    centre: transducer centre (m); normal: unit vector pointing toward the brain; x, y, z: global axes (m);
    poro: porosity volume (ny, nx, nz). Returns the intensity as a (ny, nx, nz) array (0 outside the beam).
    """
    mgrid = setup.mgrid
    c_ = np.asarray(centre, float)
    n_ = np.asarray(normal, float)
    rot = compute_rot_matrix(n_, [0, 0, 1])  # aligns the transducer normal onto +z
    trans = -rot @ c_  # moves the transducer centre to the origin
    inv = rot.T
    raff = np.eye(4)
    raff[:3, :3] = inv
    raff[:3, 3] = -inv @ trans

    xf = mgrid.x
    zf = mgrid.z[:-1]
    poro_int = interp_affine_grid(x, y, z, np.transpose(poro, (1, 0, 2)), xf, xf, zf, raff)
    np.clip(poro_int, 0, 1, out=poro_int)

    c = C_BRAIN * poro_int + C_BONE * (1 - poro_int)
    rho = RHO_BRAIN * poro_int + RHO_BONE * (1 - poro_int)
    alpha = ALPHA_BRAIN * poro_int + ALPHA_BONE * (1 - poro_int)

    shape = mgrid.shape
    c_full = np.full(shape, setup.c0)
    rho_full = np.full(shape, setup.rho0)
    ca_full = np.full(shape, setup.ca0)
    c_full[:, :, 1:] = c
    rho_full[:, :, 1:] = rho
    ca_full[:, :, 1:] = alpha
    c_ref = [c_full.min(), c_full.max()]

    pressure = forward3d(mgrid, c_full, rho_full, ca_full, setup.source_p, 2 * np.pi * setup.freq, c_ref,
                         setup.nrl_gamma, setup.nrl_alpha, progress)
    intensity = np.abs(pressure) ** 2 / (2 * rho_full * c_full) * 1e6  # plane wave approximation
    intensity[(rho_full < 1) | (c_full < 1)] = 0

    inverse = np.eye(4)
    inverse[:3, :3] = rot
    inverse[:3, 3] = trans
    on_grid = interp_affine_grid(mgrid.x, mgrid.y, mgrid.z, intensity, x, y, z, inverse)
    return np.transpose(on_grid, (1, 0, 2))
