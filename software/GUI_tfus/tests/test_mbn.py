"""MBN Python port checks: py -B -m pytest tests/test_mbn.py

The last test compares the solver with results computed by the original MATLAB code; it is skipped when the
reference folder (MBN_REFERENCE_DIR, default 4_MBN/MBN_victor next to the project) is absent.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.dont_write_bytecode = True

from mbn_core import matio, streaming, surface
from mbn_core.affine import compute_rot_matrix, interp_affine_grid
from mbn_core.grid import MGrid
from mbn_core.precalc import box_smooth, grid_axes
from mbn_core.remesh import remesh
from mbn_core.render import Camera, Mesh, render
from mbn_core.solve import make_setup, solve_single_transducer


def sphere(radius_voxels=40, n=96):
    """Closed isosurface of a ball (vertices in metres, faces)."""
    ax = grid_axes(n)
    yy, xx, zz = np.meshgrid(ax, ax, ax, indexing="ij")
    volume = (np.sqrt(xx ** 2 + yy ** 2 + zz ** 2) < radius_voxels * 0.001).astype(float)
    return surface.isosurface(box_smooth(volume), 0.5, ax, ax, ax), volume


def test_grid_odd_axes():
    grid = MGrid(1e-3, 11e-3, 1e-3, 11e-3, 2e-3, 20e-3)
    assert grid.shape == (11, 11, 11)
    assert np.allclose(grid.x, np.arange(-5, 6) * 1e-3)
    assert np.allclose(grid.kx, np.arange(-5, 6) * 2 * np.pi / 11e-3)
    assert grid.abx_vec.tolist() == [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1]
    assert np.isclose(grid.z[-1], 20e-3)


def test_rotation_aligns_and_handles_opposite_vectors():
    rng = np.random.default_rng(0)
    for _ in range(20):
        a = rng.normal(size=3)
        r = compute_rot_matrix(a, [0, 0, 1])
        assert np.allclose(r @ (a / np.linalg.norm(a)), [0, 0, 1], atol=1e-9)
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-9)
    assert np.allclose(compute_rot_matrix([0, 0, -1], [0, 0, 1]) @ [0, 0, -1], [0, 0, 1])
    assert np.allclose(compute_rot_matrix([0, 0, 2], [0, 0, 1]), np.eye(3))


def test_affine_interpolation_translation_and_bounds():
    x = np.linspace(0, 9, 10)
    data = np.add.outer(np.add.outer(x, 10 * x), 100 * x)
    shift = np.eye(4)
    shift[:3, 3] = [0.5, 0, 0]
    out = interp_affine_grid(x, x, x, data, x, x, x, shift)
    assert np.isclose(out[2, 3, 4], data[2, 3, 4] + 0.5)  # linear data: exact
    assert out[9, 3, 4] == 0  # moved outside the volume
    assert out[0, 0, 0] == 0.5


def test_bowl_source_is_normalised_and_focuses_on_axis():
    setup = make_setup([40, 40, 3, 650])
    source = setup.source_p
    assert np.isclose(np.abs(source).max(), 1.0)
    assert source.shape == setup.mgrid.shape[:2]
    # homogeneous water-like medium: the intensity on the axis peaks near the focal distance
    ax = grid_axes(64)
    poro = np.ones((64, 64, 64))
    centre = np.array([0.0, 0.0, -0.03])
    intensity = solve_single_transducer(centre, [0, 0, 1], ax, ax, ax, poro, setup)
    on_axis = intensity[32, 32, :]
    peak_z = ax[np.argmax(on_axis)]
    assert abs(peak_z - (centre[2] + 0.04)) < 0.012
    assert intensity.max() > 0


def test_surface_helpers():
    (vertices, faces), _ = sphere()
    assert len(surface.disconnected_parts(faces)) == 1
    assert len(surface.boundary_edges(faces)) == 0
    open_faces = surface.remove_faces_at_vertices(faces, np.nonzero(vertices[:, 2] > 0.02)[0])
    loops = surface.perimeters(surface.boundary_edges(open_faces))
    assert len(loops) == 1 and len(loops[0]) > 10
    values = np.full(len(faces), 3.0)
    assert np.allclose(surface.smooth_faces(faces, vertices, values), 3.0)
    assert np.allclose(surface.interp_face_to_vertex(faces, vertices, values)[np.unique(faces)], 3.0)
    centre = vertices.mean(axis=0)
    flipped = surface.orient_outward(vertices, faces[:, ::-1], centre)
    normals = surface.surface_normals(vertices, flipped)
    assert np.mean(np.sum(normals * (surface.face_centers(vertices, flipped) - centre), axis=1) > 0) > 0.99


def test_remesh_reaches_target_edge_length():
    (vertices, faces), _ = sphere()
    v, f = remesh(vertices, faces, 0.008, 3)
    edges = np.concatenate([np.linalg.norm(v[f[:, a]] - v[f[:, b]], axis=1) for a, b in ((0, 1), (0, 2), (1, 2))])
    assert 0.006 < edges.mean() < 0.010
    assert len(f) < len(faces) / 5
    assert len(surface.boundary_edges(f)) == 0  # still closed


def test_mat_roundtrip(tmp_path):
    path = tmp_path / "a.mat"
    faces = np.array([[1.0, 2, 3]])
    matio.save_mat(path, {"S": {"vertices": np.eye(3), "faces": faces}, "labels": matio.as_cell(["a", "b"], row=True),
                          "cells": matio.cell_grid([[np.ones((2, 3)), np.zeros((1, 3))]]), "v": np.arange(4.0)[:, None]})
    data = matio.load_mat(path)
    assert np.array_equal(matio.faces0(data["S"]["faces"]).reshape(-1), [0, 1, 2])
    assert list(data["labels"]) == ["a", "b"]
    assert data["cells"][0].shape == (2, 3)
    assert data["v"].shape == (4,) or data["v"].shape == (4, 1)


def test_localite_and_brainsight_parsing(tmp_path):
    message = '{"a": 1}{"coil_0_position": {"q0": 1, "qx": 0, "x": 10.0, "y": 20.0, "z": 30.0}}{"coil_0_pos'
    position = streaming.latest_coil_position(message)
    assert position["x"] == 10.0
    point = streaming.localite_to_gui(position, c_ras=[1.0, 2.0, 3.0])
    assert np.allclose(point, np.array([18.0, -9.0, 27.0]) * 0.001)
    assert streaming.latest_coil_position("no coil here") is None
    line = "Polaris Tool\t0\t0\t0\t0\t0\t12.0\t-4.0\t30.5\n"
    assert np.allclose(streaming.brainsight_point(line), [0.012, -0.004, 0.0305])
    assert streaming.brainsight_point("Other\t" + "0\t" * 9) is None
    file = tmp_path / "stream.txt"
    file.write_text("header\n" + line + "\n")
    assert np.allclose(streaming.BrainsightTail(file).poll(), [0.012, -0.004, 0.0305])


def test_renderer_depth_and_picking():
    near = Mesh(np.array([[-1, -1, 0.5], [1, -1, 0.5], [0, 1, 0.5]]) * 0.01, np.array([[0, 1, 2]]),
                np.array([1.0, 0, 0]), pickable=True, shaded=False)
    far = Mesh(np.array([[-1, -1, -0.5], [1, -1, -0.5], [0, 1, -0.5]]) * 0.03, np.array([[0, 1, 2]]),
               np.array([0.0, 0, 1]), shaded=False)
    camera = Camera(0, 0, 2000, np.zeros(3))
    camera.az, camera.el = 0, 0
    # seen from -y: use a camera looking down the z axis (elevation 90) so both triangles face it
    camera.el = 90
    result = render([far, near], camera, 100, 100, ss=1)
    assert tuple(result.image[50, 50]) == (255, 0, 0)  # the near (red) triangle hides the far one
    hit = result.pick_at(50, 50)
    assert hit is not None and hit[0] is near and hit[1] == 0
    assert abs(hit[2][2] - 0.005) < 1e-6
    assert result.pick_at(5, 5) is None
    assert tuple(result.image[5, 5]) == (255, 255, 255)


def test_solver_matches_matlab_reference():
    folder = Path(os.environ.get("MBN_REFERENCE_DIR", ROOT.parents[2].parent / "4_MBN" / "MBN_victor"))
    sim = folder / "Simulation_BrainSonix35"
    if not (sim / "checkpoints" / "pos_00001.mat").is_file():
        pytest.skip("MATLAB reference results not available")
    inputs = matio.load_mat(sim / "mSOUND_inputs.mat", ["CENTER_mv", "NOR", "Xg", "Yg", "Zg", "poro_vol"])
    app = matio.load_mat(sim / "app_data.mat", ["hmask", "transd_params"])
    setup = make_setup(np.ravel(app["transd_params"]))
    x, y, z = (np.ravel(inputs[k]) for k in ("Xg", "Yg", "Zg"))
    reference = matio.load_mat(sim / "checkpoints" / "pos_00001.mat")
    intensity = solve_single_transducer(inputs["CENTER_mv"][0], inputs["NOR"][0], x, y, z, inputs["poro_vol"], setup)
    intensity[~(app["hmask"] > 0)] = 0
    assert np.isclose(intensity.max(), float(reference["Imax"]), rtol=1e-9)


def test_auto_cut_line_goes_through_eye_and_cerebellum_tops():
    ax = grid_axes(64)
    aseg = np.zeros((64, 64, 64), int)
    ix_eye, iz_eye = np.argmin(abs(ax - 0.03)), np.argmin(abs(ax - 0.01))
    ix_cb, iz_cb = np.argmin(abs(ax + 0.03)), np.argmin(abs(ax + 0.015))
    aseg[30:34, ix_eye, iz_eye - 2:iz_eye + 1] = 259
    aseg[30:34, ix_cb, iz_cb - 3:iz_cb + 1] = 8
    from mbn_core.precalc import auto_cut_polyline
    line = auto_cut_polyline(aseg, margin=0)
    z_at = lambda x: np.interp(x, line[:, 0], line[:, 1])
    assert np.isclose(z_at(ax[ix_eye]), ax[iz_eye], atol=1e-6)
    assert np.isclose(z_at(ax[ix_cb]), ax[iz_cb], atol=1e-6)
    flat = auto_cut_polyline(np.zeros((64, 64, 64), int))  # nothing labelled: still a valid line
    assert flat.shape == (2, 2) and np.all(np.isfinite(flat))


def test_catalog_transducers_feed_the_simulation(tmp_path):
    import json
    import safety
    catalog = {item["name"]: item for item in safety.load_transducers()}
    brainsonix = catalog["BrainSonix 30 mm"]
    assert brainsonix["standoff_mm"] == 3.0 and brainsonix["focal_mm"] == 30 and brainsonix["f0_mhz"] == 0.65
    assert catalog["H-104MR-08"]["standoff_mm"] is None  # MBN then uses its default
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"name": "x", "f0_mhz": 1, "standoff_mm": -2}))
    with pytest.raises(ValueError):
        safety.TransducerCatalog(bad).load()
