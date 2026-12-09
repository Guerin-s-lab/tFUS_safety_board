"""MBN data preparation checks: py -B -m pytest tests/test_prep.py

The last test compares the preparation with the inputs MATLAB produced for a subject; it is skipped when that
folder (MBN_REFERENCE_DIR, default 4_MBN/MBN_victor next to the project) is absent.
"""

import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.dont_write_bytecode = True

from mbn_core import imaging, matio, prep


BS = chr(92)


def explicit(group, element, vr, value):
    """One explicit-VR little-endian DICOM element."""
    if vr in (b"OB", b"OW"):
        return struct.pack("<HH2sH", group, element, vr, 0) + struct.pack("<I", len(value)) + value
    return struct.pack("<HH2sH", group, element, vr, len(value)) + value


def text(value):
    value = value.encode()
    return value + b" " if len(value) % 2 else value


def write_dicom(path, image, position, uid="1.2.3", spacing=(0.5, 0.8), thickness=1.5):
    """Minimal axial slice with the tags the reader needs (identity orientation in LPS)."""
    rows, cols = image.shape
    meta = explicit(0x0002, 0x0010, b"UI", text("1.2.840.10008.1.2.1"))
    body = b"".join([
        explicit(0x0008, 0x0060, b"CS", text("MR")),
        explicit(0x0020, 0x000E, b"UI", text(uid)),
        explicit(0x0020, 0x0032, b"DS", text(BS.join(str(v) for v in position))),
        explicit(0x0020, 0x0037, b"DS", text(BS.join("100010"))),
        explicit(0x0028, 0x0002, b"US", struct.pack("<H", 1)),
        explicit(0x0028, 0x0010, b"US", struct.pack("<H", rows)),
        explicit(0x0028, 0x0011, b"US", struct.pack("<H", cols)),
        explicit(0x0028, 0x0030, b"DS", text(f"{spacing[0]}{BS}{spacing[1]}")),
        explicit(0x0028, 0x0100, b"US", struct.pack("<H", 16)),
        explicit(0x0028, 0x0103, b"US", struct.pack("<H", 0)),
        explicit(0x0028, 0x1052, b"DS", text("0")),
        explicit(0x0028, 0x1053, b"DS", text("2")),
        explicit(0x7FE0, 0x0010, b"OW", image.astype("<u2").tobytes())])
    Path(path).write_bytes(b"\0" * 128 + b"DICM" + meta + body)


def test_nifti_roundtrip_gzip_and_orientation(tmp_path):
    data = np.arange(4 * 5 * 6, dtype=np.int16).reshape(4, 5, 6)
    affine = np.array([[0, -2.0, 0, 10], [0, 0, 3.0, -4], [-1.5, 0, 0, 7], [0, 0, 0, 1]])
    for name in ("a.nii", "a.nii.gz"):
        imaging.write_nifti(tmp_path / name, data, affine)
        back, back_affine = imaging.read_nifti(tmp_path / name)
        assert np.array_equal(back, data) and np.allclose(back_affine, affine)
    assert imaging.orientation_code(affine) == "ILA"
    reoriented, new_affine = imaging.reorient(data, affine, "LIA")
    assert imaging.orientation_code(new_affine) == "LIA"
    # the same physical point keeps the same value
    point = np.array([2, 3, 4, 1.0])
    ras = affine @ point
    index = np.rint(np.linalg.inv(new_affine) @ ras).astype(int)[:3]
    assert reoriented[tuple(index)] == data[2, 3, 4]


def test_dicom_series_geometry(tmp_path):
    volume = np.random.default_rng(1).integers(0, 1000, (6, 7, 5))  # (rows, cols, slices)
    for k in range(5):
        write_dicom(tmp_path / f"s{k}.dcm", volume[:, :, k], [10.0, 20.0, 30.0 + 1.5 * k])
    write_dicom(tmp_path / "other.dcm", volume[:, :, 0], [0, 0, 0], uid="9.9")
    data, affine, info = imaging.read_dicom_series(tmp_path)
    assert data.shape == (7, 6, 5) and info["slices"] == 5
    assert np.allclose(data[:, :, 2], volume[:, :, 2].T * 2)  # rescale slope 2
    assert np.allclose(np.linalg.norm(affine[:3, :3], axis=0), [0.8, 0.5, 1.5])
    assert np.allclose(affine[:3, 3], [-10, -20, 30])  # LPS to RAS
    assert imaging.orientation_code(affine) == "LPS"


def test_conform_keeps_the_geometry():
    size = 64
    data = np.zeros((size, 70, 50), np.float32)
    data[10:20, 30:40, 5:15] = 100.0  # a block with a known physical position
    affine = np.array([[0, 0, 2.0, -30], [-1.0, 0, 0, 40], [0, 1.5, 0, -20], [0, 0, 0, 1]])
    out, new = prep.conform(data, affine, size=256)
    assert out.shape == (256, 256, 256) and out.dtype == np.uint8
    assert imaging.orientation_code(new) == "LIA"
    voxels = np.argwhere(out > 128)
    ras_out = (new @ np.append(voxels.mean(axis=0), 1))[:3]
    block = np.argwhere(data > 50).mean(axis=0)
    assert np.allclose(ras_out, (affine @ np.append(block, 1))[:3], atol=1.0)


def test_masks_and_reslice():
    seg = np.zeros((40, 40, 40), int)
    seg[8:32, 8:32, 8:32] = 3
    seg[14:26, 14:26, 14:26] = 0  # a hole inside the head
    seg[8:32, 8:32, 8:12] = prep.SKULL_LABEL
    mask = prep.head_mask(seg)
    assert mask[20, 20, 20]  # hole filled
    assert not mask[2, 2, 2]
    assert prep.uniform_porosity(seg)[10, 10, 10] == 0 and prep.uniform_porosity(seg)[20, 20, 20] == 1
    volume = np.arange(24).reshape(2, 3, 4)
    assert prep.reslice(volume).shape == (2, 4, 3)
    assert prep.reslice(volume)[1, 0, 2] == volume[1, 0, 0]  # permute [1 3 2] then flip the last axis


def test_pipeline_with_existing_segmentation(tmp_path):
    seg = np.zeros((256, 256, 256), np.int32)
    centre = np.array([128, 128, 128])
    grid = np.indices(seg.shape).transpose(1, 2, 3, 0)
    radius = np.linalg.norm(grid - centre, axis=-1)
    seg[radius < 70] = 258
    seg[radius < 62] = prep.SKULL_LABEL
    seg[radius < 56] = 3
    seg[radius < 30] = 10
    affine = prep.conformed_affine([1.0, 2.0, 3.0])
    imaging.write_nifti(tmp_path / "given_seg.nii", seg, affine)
    pipeline = prep.Prep(tmp_path / "subject", log=lambda *_: None)
    stages = []
    reports = pipeline.run(existing_seg=tmp_path / "given_seg.nii", stages=("segment", "porosity", "hmask", "export"),
                           stage_callback=lambda s, st: stages.append((s, st)))
    assert [s for s, st in stages if st == "done"] == ["segment", "porosity", "hmask", "export"]
    assert reports["segment"]["skull_voxels"] > 0 and not reports["segment"]["warnings"]
    assert np.allclose(pipeline.c_ras, prep.grid_centre(affine, seg.shape))
    paths = pipeline.inputs()
    assert matio.load_mat(paths["aseg"])["aseg"].shape == (256, 256, 256)
    assert np.allclose(np.ravel(matio.load_mat(paths["offset"])["c_ras"]), pipeline.c_ras)
    assert matio.load_mat(paths["hmask"])["hmask"].sum() == prep.reslice(pipeline.hmask).sum()


def test_pipeline_reports_missing_segmentation(tmp_path):
    pipeline = prep.Prep(tmp_path / "subject", log=lambda *_: None)
    with pytest.raises(RuntimeError):
        pipeline.run(stages=("porosity",))


def test_matches_matlab_preparation():
    folder = Path(os.environ.get("MBN_REFERENCE_DIR", ROOT.parents[2].parent / "4_MBN" / "MBN_victor"))
    if not (folder / "seg.nii").is_file() or not (folder / "mbn_inputs" / "hmask_resliced.mat").is_file():
        pytest.skip("MATLAB reference inputs not available")
    seg, _ = imaging.read_nifti(folder / "seg.nii")
    seg = np.rint(seg).astype(int)
    reference = matio.load_mat(folder / "mbn_inputs" / "hmask_resliced.mat")["hmask"] > 0
    assert np.array_equal(prep.reslice(prep.head_mask(seg)), reference)
    assert np.array_equal(prep.reslice(seg), matio.load_mat(folder / "mbn_inputs" / "aseg_resliced.mat")["aseg"])
