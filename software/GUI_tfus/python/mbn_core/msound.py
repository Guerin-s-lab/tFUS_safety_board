"""mSOUND forward projection (port of Forward3D_fund.m, solver 2 'correction' + 'NRL', no reflection).

This is the only configuration used by the MBN pre-calculation: strongly inhomogeneous medium (skull),
split-step Fourier with two reference sound speeds, trapezoidal rule, non-reflecting layer, double precision.
"""

import numpy as np
from scipy import fft as sfft

THRESHOLD = 10.0  # filter cutoff removing the singularity on the radiation circle (empirical, as in MATLAB)


def _fft2(a):
    """Centred 2D FFT (fftshift(fft2(a)))."""
    return np.fft.fftshift(sfft.fft2(a))


def _ifft2(a):
    """Inverse of `_fft2` (ifft2(ifftshift(a)))."""
    return sfft.ifft2(np.fft.ifftshift(a))


def _interp_weight(c, c_ref, index):
    """Reference-velocity interpolation weight H(:,:,:,index) for the sound speed field `c`."""
    n = len(c_ref)
    h = np.zeros_like(c)
    if n == 2:
        if index == 0:
            sel = (c >= c_ref[0]) & (c < c_ref[1])
            h[sel] = (c_ref[1] - c[sel]) / (c_ref[1] - c_ref[0])
        else:
            sel = (c >= c_ref[0]) & (c <= c_ref[1])
            h[sel] = (c[sel] - c_ref[0]) / (c_ref[1] - c_ref[0])
        return h
    if index == 0:
        sel = (c >= c_ref[0]) & (c < c_ref[1])
        h[sel] = (c_ref[1] - c[sel]) / (c_ref[1] - c_ref[0])
    elif index < n - 1:
        sel = (c >= c_ref[index - 1]) & (c < c_ref[index])
        h[sel] = (c[sel] - c_ref[index - 1]) / (c_ref[index] - c_ref[index - 1])
        sel = (c >= c_ref[index]) & (c < c_ref[index + 1])
        h[sel] += (c_ref[index + 1] - c[sel]) / (c_ref[index + 1] - c_ref[index])
    else:
        sel = (c >= c_ref[index - 1]) & (c <= c_ref[index])
        h[sel] = (c[sel] - c_ref[index - 1]) / (c_ref[index] - c_ref[index - 1])
    return h


def forward3d(mgrid, c, rho, ca, source_p, omega, c_ref, nrl_gamma=0.1, nrl_alpha=0.3, progress=None):
    """Project the field `source_p` (plane z=0) through the medium and return the complex pressure (nx, ny, nz).

    c, rho, ca: medium fields (nx, ny, nz) in m/s, kg/m^3 and dB/(MHz*cm); c_ref: reference sound speeds.
    """
    nx, ny, nz = mgrid.shape
    c_ref = np.sort(np.asarray(c_ref, float))
    if c_ref.size < 2:
        raise ValueError("The number of reference sound velocities should be larger than one.")

    # M term (absorption) and non-reflecting layer
    alpha_np = np.abs(ca * (omega / 2 / np.pi / 1e6)) * 100 * 0.1151
    m_linear = 2j * alpha_np * omega / c
    cosh2 = 1.0 / np.cosh(nrl_alpha * mgrid.abx_vec) ** 2
    cosh2y = 1.0 / np.cosh(nrl_alpha * mgrid.aby_vec) ** 2
    m_gamma = (cosh2[:, None] + cosh2y[None, :]) * nrl_gamma * 1j * omega
    m_linear = m_linear + m_gamma[:, :, None]

    kt = (mgrid.kx[:, None] * np.ones((1, ny))) ** 2 + (np.ones((nx, 1)) * mgrid.ky[None, :]) ** 2
    expn2, expn3, kz, phase_ref = [], [], [], []
    with np.errstate(all="ignore"):
        for ref in c_ref:
            k2 = omega ** 2 / ref ** 2 - kt
            k = np.sqrt(k2.astype(complex))
            k = np.where(k.imag == 0, -k, k)  # propagating waves get a negative real kz, as in MATLAB
            e2 = np.exp(1j * k * mgrid.dz)
            expn2.append(e2)
            expn3.append(mgrid.dz * e2 / (2j * k))
            kz.append(k)
            phase_ref.append(np.exp(1j * omega / ref * mgrid.dz))
    cut = [np.abs(k) < THRESHOLD for k in kz]

    pressure = np.zeros((nx, ny, nz), dtype=complex)
    pressure[:, :, 0] = source_p
    f = source_p.astype(complex)
    excit_f = _fft2(f)
    for plane in range(nz - 1):
        m = _fft2(m_linear[:, :, plane] * f)
        acc = np.zeros((nx, ny), dtype=complex)
        phase_medium = np.exp(-1j * omega / c[:, :, plane] * mgrid.dz)
        for index in range(len(c_ref)):
            f1 = excit_f * expn2[index] + expn3[index] * m
            f1 = np.nan_to_num(f1, nan=0.0, posinf=0.0, neginf=0.0)
            f1[cut[index]] = 0
            f1 = _ifft2(f1)
            m1 = _fft2(m_linear[:, :, plane + 1] * f1)
            with np.errstate(all="ignore"):
                f2 = excit_f * expn2[index] + 0.5 * expn3[index] * (m + m1 / expn2[index])
            f2 = np.nan_to_num(f2, nan=0.0, posinf=0.0, neginf=0.0)
            f2[cut[index]] = 0
            f2 = _ifft2(f2) * phase_ref[index] * phase_medium
            acc += f2 * _interp_weight(c[:, :, plane], c_ref, index)
        # plane-wave transmission coefficient between plane and plane+1
        z_prev = rho[:, :, plane] * c[:, :, plane]
        z_next = rho[:, :, plane + 1] * c[:, :, plane + 1]
        f = acc * (2 * z_next / (z_prev + z_next))
        excit_f = _fft2(f)
        pressure[:, :, plane + 1] = f
        if progress is not None:
            progress(plane + 1, nz - 1)
    return pressure
