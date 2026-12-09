"""Reading and writing the MATLAB .mat files of the MBN result folders (v5 and v7.3 HDF5), without MATLAB.

Arrays come back with their MATLAB shape (HDF5 files store dimensions reversed). Faces keep their 1-based
indices here; use `faces0` to convert. Only the pieces MBN needs are decoded: numeric arrays, cells, structs,
char arrays.
"""

import numpy as np
import h5py
from scipy import io as sio


def faces0(faces):
    """Convert 1-based MATLAB faces (float) to a 0-based int array."""
    return np.asarray(faces).astype(np.int64) - 1


def _h5_value(file, node):
    """Decode one HDF5 node (dataset or group) of a v7.3 .mat file into Python data."""
    if isinstance(node, h5py.Group):
        return {key: _h5_value(file, node[key]) for key in node.keys()}
    cls = node.attrs.get("MATLAB_class", b"")
    cls = cls.decode() if isinstance(cls, bytes) else str(cls)
    raw = node[()]
    if cls == "char":
        return "".join(chr(int(v)) for v in np.asarray(raw).ravel())
    if cls == "cell":
        refs = np.asarray(raw)
        out = np.empty(refs.shape[::-1], dtype=object)
        for index in np.ndindex(refs.shape):
            out[index[::-1]] = _h5_value(file, file[refs[index]])
        if 1 in out.shape:
            return list(out.ravel())
        return out
    arr = np.asarray(raw)
    if arr.dtype.names and "real" in arr.dtype.names:
        arr = arr["real"] + 1j * arr["imag"]
    return arr.T


def _is_h5(path):
    """True for MATLAB v7.3 (HDF5) files."""
    return h5py.is_hdf5(str(path))


def load_mat(path, names=None):
    """Load variables of a .mat file into a dict (all variables, or only `names`)."""
    if _is_h5(path):
        with h5py.File(path, "r") as file:
            keys = [k for k in file.keys() if k not in ("#refs#", "#subsystem#") and (names is None or k in names)]
            out = {}
            for key in keys:
                if file[key].attrs.get("MATLAB_class", b"") == b"set_grid":
                    continue  # opaque MATLAB object, rebuilt from its parameters instead
                out[key] = _h5_value(file, file[key])
            return out
    data = sio.loadmat(str(path), variable_names=names, simplify_cells=True)
    return {k: v for k, v in data.items() if not k.startswith("__")}


def save_mat(path, variables):
    """Write variables to a compressed v5 .mat file (readable by MATLAB and by `load_mat`)."""
    sio.savemat(str(path), variables, do_compression=True, oned_as="column")


def as_cell(items, row=False):
    """Pack a Python list into a column (or row) cell array for `save_mat`."""
    out = np.empty((1, len(items)) if row else (len(items), 1), dtype=object)
    for index, item in enumerate(items):
        out[(0, index) if row else (index, 0)] = item
    return out


def cell_grid(rows):
    """Pack a list of equal-length lists into a 2-D cell array for `save_mat`."""
    out = np.empty((len(rows), len(rows[0]) if rows else 0), dtype=object)
    for i, row in enumerate(rows):
        for j, item in enumerate(row):
            out[i, j] = item
    return out
