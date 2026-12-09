"""Reading and writing MRI volumes without nibabel: NIfTI-1 (.nii, .nii.gz) and uncompressed DICOM series.

Volumes are `(data, affine)` with `data[i, j, k]` and `affine` the 4x4 voxel-to-RAS matrix (millimetres).
"""

import gzip
import struct
from pathlib import Path

import numpy as np

NIFTI_TYPES = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64, 256: np.int8,
               512: np.uint16, 768: np.uint32, 1024: np.int64, 1280: np.uint64}
NIFTI_CODES = {np.dtype(t): code for code, t in NIFTI_TYPES.items()}


class ImageError(Exception):
    """A file that cannot be read as an MRI volume."""


# =============================================================================
# 1. NIfTI-1
# =============================================================================

def _open(path, mode="rb"):
    """File handle, gzip-aware."""
    return gzip.open(path, mode) if str(path).lower().endswith(".gz") else open(path, mode)


def _quaternion_affine(header, endian):
    """Voxel-to-RAS matrix from the qform fields."""
    b, c, d = struct.unpack(endian + "3f", header[256:268])
    qx, qy, qz = struct.unpack(endian + "3f", header[268:280])
    pix = struct.unpack(endian + "8f", header[76:108])
    a = np.sqrt(max(0.0, 1.0 - b * b - c * c - d * d))
    rot = np.array([
        [a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
        [2 * (b * c + a * d), a * a + c * c - b * b - d * d, 2 * (c * d - a * b)],
        [2 * (b * d - a * c), 2 * (c * d + a * b), a * a + d * d - b * b - c * c]])
    qfac = -1.0 if pix[0] < 0 else 1.0
    affine = np.eye(4)
    affine[:3, :3] = rot * np.array([pix[1], pix[2], pix[3] * qfac])
    affine[:3, 3] = [qx, qy, qz]
    return affine


def read_nifti(path):
    """Load a NIfTI-1 file; returns (data (i, j, k), affine). A 4-D file gives its first volume."""
    with _open(path) as handle:
        raw = handle.read()
    for endian in ("<", ">"):
        if struct.unpack(endian + "i", raw[:4])[0] == 348:
            break
    else:
        raise ImageError(f"{path}: not a NIfTI-1 file.")
    dims = struct.unpack(endian + "8h", raw[40:56])
    code = struct.unpack(endian + "h", raw[70:72])[0]
    if code not in NIFTI_TYPES:
        raise ImageError(f"{path}: unsupported NIfTI data type {code}.")
    offset = int(struct.unpack(endian + "f", raw[108:112])[0])
    slope, inter = struct.unpack(endian + "2f", raw[112:120])
    shape = tuple(int(n) for n in dims[1:4])
    dtype = np.dtype(NIFTI_TYPES[code]).newbyteorder(endian)
    count = int(np.prod(shape))
    data = np.frombuffer(raw, dtype=dtype, count=count, offset=offset).reshape(shape, order="F")
    data = data.astype(dtype.newbyteorder("="))
    if slope not in (0.0, 1.0) or inter != 0.0:
        data = data.astype(np.float32) * (slope or 1.0) + inter
    qform, sform = struct.unpack(endian + "2h", raw[252:256])
    if sform > 0:
        rows = struct.unpack(endian + "12f", raw[280:328])
        affine = np.vstack([np.array(rows).reshape(3, 4), [0, 0, 0, 1]])
    elif qform > 0:
        affine = _quaternion_affine(raw, endian)
    else:
        pix = struct.unpack(endian + "8f", raw[76:108])
        affine = np.diag([pix[1] or 1.0, pix[2] or 1.0, pix[3] or 1.0, 1.0])
    return data, affine


def write_nifti(path, data, affine):
    """Write a 3-D volume as NIfTI-1 (sform only); .gz extension compresses."""
    data = np.asarray(data)
    if data.dtype == np.bool_:
        data = data.astype(np.uint8)
    if data.dtype not in NIFTI_CODES:
        data = data.astype(np.float32)
    header = bytearray(352)
    struct.pack_into("<i", header, 0, 348)
    struct.pack_into("<8h", header, 40, 3, *data.shape[:3], 1, 1, 1, 1)
    struct.pack_into("<h", header, 70, NIFTI_CODES[data.dtype])
    struct.pack_into("<h", header, 72, data.dtype.itemsize * 8)
    voxel = np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)
    struct.pack_into("<8f", header, 76, 1.0, *voxel, 0, 0, 0, 0)
    struct.pack_into("<f", header, 108, 352.0)
    struct.pack_into("<h", header, 254, 1)
    struct.pack_into("<12f", header, 280, *np.asarray(affine)[:3].ravel())
    header[344:348] = b"n+1\0"
    with _open(path, "wb") as handle:
        handle.write(bytes(header))
        handle.write(np.ascontiguousarray(data.astype(data.dtype.newbyteorder("<")).T).tobytes())
    return Path(path)


# =============================================================================
# 2. DICOM series (uncompressed, one frame per file)
# =============================================================================

LONG_VR = {b"OB", b"OW", b"OF", b"SQ", b"UT", b"UN", b"OD", b"OL", b"UC", b"UR"}
WANTED = {(0x0008, 0x0060), (0x0020, 0x000E), (0x0020, 0x0032), (0x0020, 0x0037), (0x0028, 0x0010),
          (0x0028, 0x0011), (0x0028, 0x0030), (0x0028, 0x0100), (0x0028, 0x0103), (0x0028, 0x1052),
          (0x0028, 0x1053), (0x0028, 0x0002), (0x0028, 0x0004), (0x0002, 0x0010), (0x0018, 0x0050),
          (0x0020, 0x0013), (0x0008, 0x103E)}
PIXEL_DATA = (0x7FE0, 0x0010)


def read_dicom_file(path):
    """Header fields and pixel data of one DICOM file as (dict, bytes)."""
    raw = Path(path).read_bytes()
    pos = 132 if raw[128:132] == b"DICM" else 0
    explicit = True
    little = True
    fields = {}
    pixels = None
    while pos + 8 <= len(raw):
        group, element = struct.unpack_from("<HH", raw, pos)
        if group != 0x0002 and not little:
            group, element = struct.unpack_from(">HH", raw, pos)
        tag = (group, element)
        if group == 0xFFFE:  # item / delimiter: descend, do not skip
            pos += 8
            continue
        vr = raw[pos + 4:pos + 6]
        use_explicit = explicit or group == 0x0002
        if use_explicit and vr.isalpha() and vr.isupper():
            if vr in LONG_VR:
                length = struct.unpack_from("<I", raw, pos + 8)[0]
                head = 12
            else:
                length = struct.unpack_from("<H", raw, pos + 6)[0]
                head = 8
        else:
            vr = b""
            length = struct.unpack_from("<I", raw, pos + 4)[0]
            head = 8
        if length == 0xFFFFFFFF:  # undefined length sequence: parse its items in place
            pos += head
            continue
        if vr == b"SQ":
            pos += head
            continue
        value = raw[pos + head:pos + head + length]
        pos += head + length
        if tag == PIXEL_DATA:
            pixels = value
            break
        if tag in WANTED and tag not in fields:
            fields[tag] = (vr, value)
        if tag == (0x0002, 0x0010):
            syntax = value.rstrip(b"\0 ").decode("ascii", "ignore")
            explicit = syntax != "1.2.840.10008.1.2"
            if syntax == "1.2.840.10008.1.2.2":
                raise ImageError("Big-endian DICOM is not supported.")
            if syntax not in ("1.2.840.10008.1.2", "1.2.840.10008.1.2.1"):
                raise ImageError(f"Compressed DICOM ({syntax}) is not supported: convert the series to NIfTI "
                                 "(dcm2niix) and load the .nii.")
    if pixels is None:
        raise ImageError(f"{path}: no pixel data.")
    return fields, pixels


def _text(fields, tag, default=""):
    item = fields.get(tag)
    return default if item is None else item[1].decode("ascii", "ignore").strip("\0 ")


def _numbers(fields, tag):
    text = _text(fields, tag)
    return [float(v) for v in text.split("\\")] if text else []


def _int(fields, tag, default=0):
    item = fields.get(tag)
    if item is None:
        return default
    vr, value = item
    if vr == b"US" or (not vr and len(value) == 2):
        return struct.unpack("<H", value[:2])[0]
    return int(float(value.decode("ascii", "ignore").strip("\0 ")))


def read_dicom_series(folder):
    """Read the largest image series of a folder of DICOM files; returns (data (i, j, k), affine, info)."""
    files = [p for p in sorted(Path(folder).iterdir()) if p.is_file()]
    series = {}
    for path in files:
        try:
            fields, pixels = read_dicom_file(path)
        except (ImageError, struct.error):
            raise
        except Exception:
            continue
        if (0x0020, 0x0032) not in fields or (0x0028, 0x0010) not in fields:
            continue
        series.setdefault(_text(fields, (0x0020, 0x000E)), []).append((fields, pixels))
    if not series:
        raise ImageError(f"{folder}: no readable DICOM images.")
    uid = max(series, key=lambda key: len(series[key]))
    items = series[uid]
    fields0 = items[0][0]
    rows, cols = _int(fields0, (0x0028, 0x0010)), _int(fields0, (0x0028, 0x0011))
    bits = _int(fields0, (0x0028, 0x0100), 16)
    signed = _int(fields0, (0x0028, 0x0103), 0)
    dtype = {(8, 0): np.uint8, (8, 1): np.int8, (16, 0): np.uint16, (16, 1): np.int16}.get((bits, signed))
    if dtype is None or _int(fields0, (0x0028, 0x0002), 1) != 1:
        raise ImageError("Only single-channel 8 or 16 bit DICOM images are supported.")
    iop = _numbers(fields0, (0x0020, 0x0037))
    row_dir, col_dir = np.array(iop[:3]), np.array(iop[3:])
    normal = np.cross(row_dir, col_dir)
    items = [it for it in items if _int(it[0], (0x0028, 0x0010)) == rows and _int(it[0], (0x0028, 0x0011)) == cols]
    items.sort(key=lambda it: float(np.dot(_numbers(it[0], (0x0020, 0x0032)), normal)))
    positions = np.array([_numbers(it[0], (0x0020, 0x0032)) for it in items])
    slices = []
    for fields, pixels in items:
        image = np.frombuffer(pixels, dtype=dtype, count=rows * cols).reshape(rows, cols).astype(np.float32)
        slope = _numbers(fields, (0x0028, 0x1053)) or [1.0]
        inter = _numbers(fields, (0x0028, 0x1052)) or [0.0]
        slices.append(image.T * slope[0] + inter[0])  # (i = column, j = row)
    data = np.stack(slices, axis=2)
    spacing = _numbers(fields0, (0x0028, 0x0030)) or [1.0, 1.0]  # (row spacing, column spacing)
    if len(positions) > 1:
        step = (positions[-1] - positions[0]) / (len(positions) - 1)
    else:
        step = normal * (_numbers(fields0, (0x0018, 0x0050)) or [1.0])[0]
    lps = np.eye(4)
    lps[:3, 0] = row_dir * spacing[1]
    lps[:3, 1] = col_dir * spacing[0]
    lps[:3, 2] = step
    lps[:3, 3] = positions[0]
    affine = np.diag([-1.0, -1.0, 1.0, 1.0]) @ lps  # LPS (DICOM) to RAS
    info = {"series": _text(fields0, (0x0008, 0x103E)) or uid, "slices": len(items),
            "skipped": sum(len(v) for v in series.values()) - len(items)}
    return data, affine, info


def load_mri(path):
    """Load a NIfTI file or a DICOM folder; returns (data, affine, description)."""
    path = Path(path)
    if path.is_dir():
        data, affine, info = read_dicom_series(path)
        return data, affine, f"DICOM series '{info['series']}', {info['slices']} slices"
    data, affine = read_nifti(path)
    return data, affine, "NIfTI"


# =============================================================================
# 3. Orientation
# =============================================================================

def orientation_code(affine):
    """Axis codes of a voxel-to-RAS matrix, e.g. 'LIA' (the direction each voxel axis points to)."""
    rotation = np.asarray(affine)[:3, :3]
    letters = []
    for axis in range(3):
        column = rotation[:, axis]
        world = int(np.argmax(np.abs(column)))
        letters.append(("RL", "AP", "SI")[world][0 if column[world] > 0 else 1])
    return "".join(letters)


def reorient(data, affine, code="LIA"):
    """Permute and flip the axes (no resampling) so the voxel axes point to `code`; returns (data, affine)."""
    affine = np.asarray(affine, float)
    current = orientation_code(affine)
    if current == code:
        return data, affine
    opposite = {"R": "L", "L": "R", "A": "P", "P": "A", "S": "I", "I": "S"}
    out_axes, flips = [], []
    for letter in code:
        for axis, own in enumerate(current):
            if own == letter or own == opposite[letter]:
                out_axes.append(axis)
                flips.append(own != letter)
                break
    data = np.transpose(data, out_axes)
    new_affine = affine.copy()
    new_affine[:3, :3] = affine[:3, :3][:, out_axes]
    for axis, flip in enumerate(flips):
        if flip:
            data = np.flip(data, axis)
            new_affine[:3, 3] += new_affine[:3, axis] * (data.shape[axis] - 1)
            new_affine[:3, axis] *= -1
    return np.ascontiguousarray(data), new_affine
