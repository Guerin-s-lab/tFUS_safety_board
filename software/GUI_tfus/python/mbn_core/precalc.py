"""Pre-calculation pipeline (port of the non-graphical parts of precalc_GUI.mlapp).

Steps: head mesh -> cut and normals -> mSOUND for every scalp position -> beam surfaces and scalp maps -> files.
Output files and variable names are those of the MATLAB version (app_data, mSOUND_inputs, SOL_Beams, SOL_ScalpMaps).
"""

import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import ATLAS_INDICES, ATLAS_LABELS, C_BRAIN, RHO_BRAIN
from . import matio
from .remesh import remesh
from .solve import SimSetup, make_setup, solve_single_transducer
from .surface import (cut_below_polyline, face_centers, interp_face_to_vertex, isosurface, largest_part,
                      smooth_faces, surface_normals)

BEAM_VALUES = np.arange(0.05, 1.0 + 1e-9, 0.3)  # isosurface levels as fractions of the beam maximum
VOXEL = 0.001  # the input volumes are assumed to be 1 mm isotropic


def grid_axes(n, dx=VOXEL):
    """Axis of n voxels of size dx centred on 0 (linspace(-(L-dx)/2, (L-dx)/2, n))."""
    length = n * dx
    return np.linspace(-(length - dx) / 2, (length - dx) / 2, n)


def box_smooth(volume):
    """MATLAB smooth3(volume, 'box', 3): 3x3x3 moving average, zero padded."""
    return ndimage.uniform_filter(np.asarray(volume, float), size=3, mode="constant")


def generate_head_mesh(hmask, edge_length_mm, log=None):
    """Scalp surface of the head mask remeshed to `edge_length_mm`; returns (vertices, faces) in metres.

    Winding is chosen so that `-surface_normals` (the normals shown in the GUI) point away from the head.
    """
    nz, ny, nx = hmask.shape[2], hmask.shape[0], hmask.shape[1]
    x, y, z = grid_axes(nx), grid_axes(ny), grid_axes(nz)
    vertices, faces = isosurface(box_smooth(hmask), 0.5, x, y, z)
    vertices, faces = remesh(vertices, faces, edge_length_mm * 0.001, 5, log=log)
    faces = largest_part(faces)
    return orient_normals(vertices, faces)


def orient_normals(vertices, faces):
    """Flip the winding when `-surface_normals` mostly point toward the mesh centre (GUI convention: outward)."""
    nor = -surface_normals(vertices, faces)
    outward = np.mean(np.sum(nor * (face_centers(vertices, faces) - vertices.mean(axis=0)), axis=1) > 0)
    return vertices, (faces if outward >= 0.5 else faces[:, ::-1].copy())


def scalp_geometry(vertices, faces, polyline=None):
    """Scalp patch used for the pre-calculation: faces below the polyline removed, centres and normals.

    polyline: (k, 2) array [x, z] in metres or None. Returns (faces, CENTER, NOR) with NOR = -surface normal.
    """
    if polyline is not None and len(polyline) >= 2:
        faces = cut_below_polyline(vertices, faces, np.asarray(polyline, float))
    return faces, face_centers(vertices, faces), -surface_normals(vertices, faces)


EYE_LABELS = (259,)  # SAMSEG eye fluid
CEREBELLUM_LABELS = (7, 8, 46, 47)


def auto_cut_polyline(aseg, reach=0.2, margin=0.006):
    """Cut line [x, z] (metres) replacing the hand-drawn "remove faces below eyes/ears" polyline.

    A straight line in the sagittal plane through the top of the eyes (anterior) and the top of the cerebellum
    (posterior), lowered by `margin` and extended `reach` metres on both sides. Without eyes it is horizontal at the cerebellum top;
    without cerebellum either, at the volume centre. Axes: x anterior, z up (volume layout (ny, nx, nz)).
    """
    aseg = np.asarray(aseg)
    ax = grid_axes(aseg.shape[1])
    az = grid_axes(aseg.shape[2])

    def anchor(labels):
        mask = np.isin(aseg, labels)
        if not mask.any():
            return None
        _, ix, iz = np.nonzero(mask)
        return float(ax[ix].mean()), float(az[iz].max())

    eye, cerebellum = anchor(EYE_LABELS), anchor(CEREBELLUM_LABELS)
    if cerebellum is None:
        cerebellum = (-0.03, 0.0)
    if eye is None or abs(eye[0] - cerebellum[0]) < 0.02:
        eye = (cerebellum[0] + 0.1, cerebellum[1])
    slope = (eye[1] - cerebellum[1]) / (eye[0] - cerebellum[0])
    xs = np.array([cerebellum[0] - reach, eye[0] + reach])
    return np.stack([xs, cerebellum[1] - margin + slope * (xs - cerebellum[0])], axis=1)


@dataclass
class PrecalcInputs:
    """Everything `run_precalc` needs. Volumes are (ny, nx, nz) as in the MATLAB files."""

    hmask: np.ndarray
    poro: np.ndarray
    aseg: np.ndarray
    skin_vertices: np.ndarray
    skin_faces: np.ndarray
    us_faces: np.ndarray
    center: np.ndarray
    nor: np.ndarray  # pointing away from the head
    transd_params: tuple  # focal distance mm, aperture diameter mm, distance to scalp mm, frequency kHz
    polyline: np.ndarray = None
    edge_length: float = 8.0
    ainds: list = field(default_factory=lambda: list(ATLAS_INDICES))
    alabels: list = field(default_factory=lambda: list(ATLAS_LABELS))


# ---------------------------------------------------------------------------------------------------------------
# Worker side (one scalp position)
# ---------------------------------------------------------------------------------------------------------------

_W = {}


def _worker_init(work_dir, setup, centers, normals, values, remesh_beams):
    """Process initialiser: memory-map the volumes once and keep the read-only data in module globals."""
    try:
        import numba
        numba.set_num_threads(1)  # the pool already uses every core
    except Exception:
        pass
    work = Path(work_dir)
    _W["poro"] = np.load(work / "poro.npy", mmap_mode="r")
    _W["hmask"] = np.load(work / "hmask.npy", mmap_mode="r")
    aseg = np.load(work / "aseg.npy", mmap_mode="r")
    _W["setup"] = setup
    _W["centers"], _W["normals"], _W["values"] = centers, normals, values
    _W["remesh_beams"] = remesh_beams
    _W["x"], _W["y"], _W["z"] = (np.load(work / f"{a}.npy") for a in ("x", "y", "z"))
    _W["labels"] = [np.flatnonzero((np.asarray(aseg).ravel() == a) & (np.asarray(_W["hmask"]).ravel() > 0))
                    for a in np.load(work / "ainds.npy")]
    _W["work"] = work


def beam_surfaces(intensity, imax, values, x, y, z, remesh_beams=True):
    """Isosurfaces of the beam at the given fractions of its maximum, each as (vertices, 0-based faces)."""
    out = []
    for value in values:
        level = value * imax
        mask = intensity > level
        if not mask.any():
            out.append((np.zeros((0, 3)), np.zeros((0, 3), np.int64)))
            continue
        lo, hi = [], []
        for axis in range(3):
            other = tuple(a for a in range(3) if a != axis)
            hit = np.flatnonzero(mask.any(axis=other))
            lo.append(max(hit[0] - 1, 0))
            hi.append(min(hit[-1] + 2, mask.shape[axis]))
        crop = intensity[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        verts, faces = _iso_crop(crop, level, x, y, z, lo, hi)
        if remesh_beams and len(faces) > 500:
            verts, faces = remesh(verts, faces, 0.001, 1)
        out.append((verts, faces))
    return out


def _iso_crop(crop, level, x, y, z, lo, hi):
    """Isosurface of a cropped (ny, nx, nz) block, with the matching slices of the axes."""
    return isosurface(crop, level, x[lo[1]:hi[1]], y[lo[0]:hi[0]], z[lo[2]:hi[2]])


def _position(index, centers, normals, setup, poro, hmask, labels, x, y, z, values, remesh_beams):
    """Solve one position: returns (imax, mean intensity per label, beam surfaces)."""
    intensity = solve_single_transducer(centers[index], normals[index], x, y, z, poro, setup)
    intensity = intensity * (np.asarray(hmask) > 0)
    imax = float(intensity.max())
    flat = intensity.ravel()
    power = np.array([flat[idx].mean() if len(idx) else 0.0 for idx in labels])
    return imax, power, beam_surfaces(intensity, imax, values, x, y, z, remesh_beams)


def _worker_task(index):
    """Compute position `index` in a worker process and write its checkpoint."""
    w = _W
    imax, power, beams = _position(index, w["centers"], w["normals"], w["setup"], w["poro"], w["hmask"],
                                   w["labels"], w["x"], w["y"], w["z"], w["values"], w["remesh_beams"])
    _write_checkpoint(w["work"] / "checkpoints" / f"pos_{index + 1:05d}.npz", imax, power, beams)
    return index


def _write_checkpoint(path, imax, power, beams):
    """Atomically store one position (compressed npz)."""
    data = {"imax": np.array(imax), "power": power}
    for j, (v, f) in enumerate(beams):
        data[f"v{j}"], data[f"f{j}"] = v, f
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **data)
    os.replace(tmp, path)


def _read_checkpoint(path, n_values):
    """Read one checkpoint back."""
    with np.load(path) as data:
        return float(data["imax"]), data["power"], [(data[f"v{j}"], data[f"f{j}"]) for j in range(n_values)]


# ---------------------------------------------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------------------------------------------

class Cancelled(Exception):
    """Raised when the user cancels a running pre-calculation."""


def run_precalc(inp, out_folder, workers=4, log=print, progress=None, cancel=None,
                accurate_source=True, remesh_beams=True, keep_checkpoints=False, positions=None):
    """Run the whole pre-calculation and write the four result files into `out_folder`.

    progress(done, total) is called after each position; cancel() returning True aborts (checkpoints are kept,
    so running again resumes). `positions` limits the run to a list of 0-based indices (timing tests): the final
    files are then not written. Returns the output folder.
    """
    out = Path(out_folder)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "_work"
    (work / "checkpoints").mkdir(parents=True, exist_ok=True)
    hmask = np.asarray(inp.hmask, float)
    poro = np.asarray(inp.poro, float)
    aseg = np.asarray(inp.aseg, np.int32)
    ny, nx, nz = hmask.shape
    x, y, z = grid_axes(nx), grid_axes(ny), grid_axes(nz)
    tp = [float(v) for v in inp.transd_params]

    log("Saving app data...")
    skin = {"vertices": inp.skin_vertices, "faces": inp.skin_faces + 1.0}
    us_vertices = inp.skin_vertices
    us = {"vertices": us_vertices, "faces": inp.us_faces + 1.0}
    matio.save_mat(out / "app_data.mat", {
        "skinS": skin, "Xg": x[:, None], "Yg": y[:, None], "Zg": z[:, None], "USpos": us, "hmask": hmask,
        "poro_vol": poro, "aseg": aseg, "CENTER": inp.center, "NOR": inp.nor,
        "PLINE_info": np.zeros((0, 2)) if inp.polyline is None else np.asarray(inp.polyline, float),
        "edge_length": float(inp.edge_length), "transd_params": np.array(tp)[None, :], "ppool": float(workers),
        "ainds": np.array(inp.ainds, float)[None, :], "alabels": matio.as_cell(list(inp.alabels), row=True),
    })

    log("Setting up mSOUND (Rayleigh-Sommerfeld source plane)...")
    center_mv = inp.center + (tp[2] / 1000.0) * inp.nor  # transducer is away from the scalp
    nor_sim = -inp.nor  # must point toward the brain
    setup = make_setup(tp, accurate_source=accurate_source)
    n_trans = len(center_mv)
    indb = np.flatnonzero(hmask.ravel() > 0)
    mgrid_d = setup.mgrid.to_dict()
    matio.save_mat(out / "mSOUND_inputs.mat", {
        "CENTER_mv": center_mv, "NOR": nor_sim, "Xg": x[:, None], "Yg": y[:, None], "Zg": z[:, None],
        "poro_vol": poro, "mgrid": mgrid_d, "source_p": setup.source_p, "FREQ": setup.freq,
        "reflection_order": 0.0, "TR_focus": setup.focus, "TR_radius": setup.radius,
        "indb": (indb + 1.0)[:, None], "Npix": float(len(indb)), "Ntrans": float(n_trans),
        "medium": {"c0": setup.c0, "rho0": setup.rho0, "beta0": 0.0, "ca0": setup.ca0, "cb0": 1.1,
                   "NRL_gamma": setup.nrl_gamma, "NRL_alpha": setup.nrl_alpha},
    })

    # volumes shared by memory map with the worker processes
    np.save(work / "poro.npy", poro)
    np.save(work / "hmask.npy", hmask)
    np.save(work / "aseg.npy", aseg)
    for name, axis in (("x", x), ("y", y), ("z", z)):
        np.save(work / f"{name}.npy", axis)
    np.save(work / "ainds.npy", np.array(inp.ainds))

    todo_all = list(range(n_trans)) if positions is None else list(positions)
    ck_dir = work / "checkpoints"
    todo = [i for i in todo_all if not (ck_dir / f"pos_{i + 1:05d}.npz").exists()]
    log(f"Running {len(todo)} mSOUND processes ({len(todo_all) - len(todo)} already done) on {workers} workers...")
    t0 = time.time()
    done = len(todo_all) - len(todo)
    if progress:
        progress(done, len(todo_all))
    init = (str(work), setup, center_mv, nor_sim, BEAM_VALUES, remesh_beams)
    if workers <= 1 or len(todo) <= 1:
        _worker_init(*init)
        for index in todo:
            if cancel and cancel():
                raise Cancelled()
            _worker_task(index)
            done += 1
            if progress:
                progress(done, len(todo_all))
    elif todo:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=init) as pool:
            futures = [pool.submit(_worker_task, i) for i in todo]
            try:
                for future in as_completed(futures):
                    future.result()
                    done += 1
                    if progress:
                        progress(done, len(todo_all))
                    if cancel and cancel():
                        raise Cancelled()
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
    log(f"mSOUND and beam meshing done in {(time.time() - t0) / 60:.1f} minutes.")
    if positions is not None:
        return out

    n_values = len(BEAM_VALUES)
    imax = np.zeros(n_trans)
    power_all = np.zeros((n_trans, len(inp.ainds)))
    vertices = [[None] * n_values for _ in range(n_trans)]
    faces = [[None] * n_values for _ in range(n_trans)]
    for i in range(n_trans):
        imax[i], power_all[i], beams = _read_checkpoint(ck_dir / f"pos_{i + 1:05d}.npz", n_values)
        for j, (v, f) in enumerate(beams):
            vertices[i][j], faces[i][j] = v, f + 1.0
    log("Saving beams...")
    matio.save_mat(out / "SOL_Beams.mat", {
        "Vertices": matio.cell_grid(vertices), "Faces": matio.cell_grid(faces),
        "I_max": imax[:, None], "values": BEAM_VALUES[None, :]})

    sm_faces = np.zeros((n_trans, len(inp.ainds)))
    sm_verts = np.zeros((len(us_vertices), len(inp.ainds)))
    surfaces = []
    smooth_aseg = None
    for k, (index, label) in enumerate(zip(inp.ainds, inp.alabels)):
        log(f"Calculating scalp maps {k + 1}/{len(inp.ainds)} ({label.replace('_', ' ')})...")
        sm_faces[:, k] = smooth_faces(inp.us_faces, us_vertices, power_all[:, k])
        sm_verts[:, k] = interp_face_to_vertex(inp.us_faces, us_vertices, sm_faces[:, k])
        v, f = isosurface(box_smooth(aseg == index), 0.5, x, y, z)
        if len(f):
            v, f = remesh(v, f, 0.001, 5)
        surfaces.append({"vertices": v, "faces": f + 1.0})
    matio.save_mat(out / "SOL_ScalpMaps.mat", {
        "scalpMaps_faces": sm_faces, "scalpMaps_verts": sm_verts, "asegSurf": matio.as_cell(surfaces),
        "ainds": np.array(inp.ainds, float)[None, :], "alabels": matio.as_cell(list(inp.alabels), row=True),
        "aseg": aseg})
    if not keep_checkpoints:
        shutil.rmtree(work, ignore_errors=True)
    log("All processes finished!")
    return out
