"""Transducer source plane: curved bowl voxel mask and Rayleigh-Sommerfeld integral
(ports of make_curved_transducer.m, rayleighSommerfeldIntegral.m and the analytic source of precalc_GUI)."""

import numba
import numpy as np
from scipy import ndimage


def make_curved_transducer(x, y, z, centre, normal, radius, aperture_diameter):
    """One-voxel shell of a spherical bowl (3D mask indexed [ix, iy, iz]).

    centre: back-most point of the bowl; normal: axis; radius: focal radius; aperture_diameter: bowl diameter.
    """
    centre = np.asarray(centre, float)
    normal = np.asarray(normal, float)
    normal = normal / np.linalg.norm(normal)
    origin = centre + normal * radius
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    inside = np.sqrt((xx - origin[0]) ** 2 + (yy - origin[1]) ** 2 + (zz - origin[2]) ** 2) <= radius
    # erosion by one voxel with 6 neighbours (iso2mesh thinbinvol); outside the box counts as inside
    eroded = ndimage.binary_erosion(inside, structure=ndimage.generate_binary_structure(3, 1), border_value=1)
    shell = inside & ~eroded
    dist = (xx - centre[0]) * normal[0] + (yy - centre[1]) * normal[1] + (zz - centre[2]) * normal[2]
    depth = radius - np.sqrt(radius ** 2 - aperture_diameter ** 2 / 4)
    shell[dist > depth] = False
    return shell


@numba.njit(cache=True, parallel=True)
def _rs(points, ox, oy, oz, c, rho, omega, out):
    """Sum of spherical waves from `points` (unit amplitude) at the observation points."""
    n_obs = ox.shape[0]
    n_src = points.shape[0]
    k = omega / c
    scale = rho * c * omega / (2 * np.pi)
    for i in numba.prange(n_obs):
        acc = 0j
        for j in range(n_src):
            dx = ox[i] - points[j, 0]
            dy = oy[i] - points[j, 1]
            dz = oz[i] - points[j, 2]
            r = np.sqrt(dx * dx + dy * dy + dz * dz)
            if r > 0:
                acc += (np.cos(k * r) - 1j * np.sin(k * r)) / r
        out[i] = 1j * scale * acc


def rayleigh_sommerfeld(points, x, y, z, c, rho, freq):
    """Pressure at observation points (x, y, z flat arrays) from unit-amplitude sources at `points` (N, 3)."""
    out = np.zeros(x.size, dtype=complex)
    _rs(np.ascontiguousarray(points, float), np.ascontiguousarray(x, float), np.ascontiguousarray(y, float),
        np.ascontiguousarray(z, float), float(c), float(rho), 2 * np.pi * float(freq), out)
    return out


def source_rayleigh_sommerfeld(mgrid, focus, radius, c_brain, rho_brain, freq):
    """Output pressure plane of the bowl (compute_source_RS), normalised to a unit maximum, shape (nx, ny)."""
    delta = focus - np.sqrt(focus ** 2 - radius ** 2)
    mask = make_curved_transducer(mgrid.x, mgrid.y, mgrid.z, [0, 0, 0], [0, 0, 1], focus, radius * 2)
    xx, yy, zz = np.meshgrid(mgrid.x, mgrid.y, mgrid.z, indexing="ij")
    points = np.column_stack([xx[mask], yy[mask], zz[mask]])
    xx2, yy2 = np.meshgrid(mgrid.x, mgrid.y, indexing="ij")
    p = rayleigh_sommerfeld(points, xx2.ravel(), yy2.ravel(), np.full(xx2.size, delta), c_brain, rho_brain, freq)
    p = p.reshape(xx2.shape)
    return p / np.abs(p).max()


def source_analytic(mgrid, focus, radius, c_brain, freq):
    """Analytic focused source (compute_source_AN): fast but less accurate than Rayleigh-Sommerfeld."""
    xx, yy = np.meshgrid(mgrid.x, mgrid.y, indexing="ij")
    delay = np.sqrt(xx ** 2 + yy ** 2 + focus ** 2) / c_brain
    delay -= delay.min()
    p = np.exp(1j * 2 * np.pi * freq * delay)
    p[np.sqrt(xx ** 2 + yy ** 2) > radius] = 0
    return p
