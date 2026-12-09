"""Loading of a pre-calculation result folder for the planning view (data side of nav_GUI)."""

from pathlib import Path

import h5py
import numpy as np

from . import matio
from .surface import boundary_edges, perimeters


def mesh_of(struct):
    """(vertices, 0-based faces) of a MATLAB struct {vertices, faces}."""
    return np.asarray(struct["vertices"], float).reshape(-1, 3), matio.faces0(np.asarray(struct["faces"]).reshape(-1, 3))


class BeamStore:
    """Beam isosurfaces of every position; read lazily from v7.3 files, held in memory for v5 files."""

    def __init__(self, path):
        """Open SOL_Beams.mat."""
        self.path = Path(path)
        self._h5 = None
        if matio._is_h5(self.path):
            self._h5 = h5py.File(self.path, "r")
            self.values = np.asarray(self._h5["values"][()]).ravel()
            self.imax = np.asarray(self._h5["I_max"][()]).ravel()
            self._vref, self._fref = self._h5["Vertices"], self._h5["Faces"]
        else:
            data = matio.load_mat(self.path)
            self.values = np.asarray(data["values"], float).ravel()
            self.imax = np.asarray(data["I_max"], float).ravel()
            self._vertices, self._faces = data["Vertices"], data["Faces"]

    def _read(self, ref):
        """One h5 reference to an (n, 3) array."""
        node = self._h5[ref]
        if node.attrs.get("MATLAB_empty", 0):
            return np.zeros((0, 3))
        return np.asarray(node[()]).T.reshape(-1, 3)

    def get(self, position):
        """List of (vertices, 0-based faces), one per isosurface level, for a 0-based position."""
        out = []
        for j in range(len(self.values)):
            if self._h5 is not None:
                # h5 stores the (Ntrans, nvalues) cell array transposed: [value, position]
                v = self._read(self._vref[j, position])
                f = self._read(self._fref[j, position])
            else:
                v = np.asarray(self._vertices[position][j], float).reshape(-1, 3)
                f = np.asarray(self._faces[position][j]).reshape(-1, 3)
            out.append((v, f.astype(np.int64) - 1))
        return out

    def close(self):
        """Release the file."""
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None


class Results:
    """Everything the planning view needs from a pre-calculation folder."""

    def __init__(self, folder):
        """Load app_data, SOL_ScalpMaps, mSOUND_inputs and open SOL_Beams of `folder`."""
        self.folder = Path(folder)
        app = matio.load_mat(self.folder / "app_data.mat", ["skinS", "USpos", "CENTER", "NOR", "transd_params"])
        maps = matio.load_mat(self.folder / "SOL_ScalpMaps.mat")
        inputs = matio.load_mat(self.folder / "mSOUND_inputs.mat", ["CENTER_mv", "FREQ"])
        self.skin = mesh_of(app["skinS"])
        self.us_vertices, self.us_faces = mesh_of(app["USpos"])
        self.center = np.asarray(app["CENTER"], float).reshape(-1, 3)
        self.nor = np.asarray(app["NOR"], float).reshape(-1, 3)
        self.transd_params = np.asarray(app["transd_params"], float).ravel()
        self.center_mv = np.asarray(inputs["CENTER_mv"], float).reshape(-1, 3)
        self.freq = float(np.ravel(inputs["FREQ"])[0])
        self.labels = [str(s) for s in maps["alabels"]]
        n_faces, n_verts = len(self.us_faces), len(self.us_vertices)
        self.maps_faces = _orient(maps["scalpMaps_faces"], n_faces)
        self.maps_verts = _orient(maps["scalpMaps_verts"], n_verts)
        self.nuclei = [mesh_of(s) for s in maps["asegSurf"]]
        self.beams = BeamStore(self.folder / "SOL_Beams.mat")
        offset = self.folder / "localite_offset.mat"
        self.c_ras = np.ravel(matio.load_mat(offset)["c_ras"]).astype(float) if offset.is_file() else None

    def close(self):
        """Release open files."""
        self.beams.close()

    # --- scalp map splitting (split_scalpmap) ---------------------------------------------------------------

    def split_hemispheres(self):
        """Faces of each hemisphere (y above / below the mean) and the perimeters of both and of the whole map."""
        centre_y = self.us_vertices[:, 1].mean()
        h1 = self.us_vertices[:, 1] > centre_y
        in_h1 = h1[self.us_faces].any(axis=1)
        in_h2 = (~h1)[self.us_faces].any(axis=1)
        faces1, faces2 = self.us_faces[in_h1], self.us_faces[in_h2]
        loops = [perimeters(boundary_edges(f)) for f in (faces1, faces2, self.us_faces)]
        return faces1, faces2, loops[0], loops[1], loops[2]

    def best_position(self, nucleus):
        """0-based position with the highest scalp-map value for a target index."""
        return int(np.argmax(self.maps_faces[:, nucleus]))

    def summary(self):
        """Best pose and intensity per target (mbn_summary.m), 1-based poses as displayed."""
        targets = []
        for k, name in enumerate(self.labels[: self.maps_faces.shape[1]]):
            column = np.where(np.isfinite(self.maps_faces[:, k]), self.maps_faces[:, k], -np.inf)
            pose = int(np.argmax(column))
            targets.append({"name": name, "pose": pose + 1, "intensity": float(column[pose])})
        f = self.freq
        mhz = f / 1e6 if f > 10000 else (f / 1e3 if f > 20 else f)
        return {"folder": str(self.folder), "ready": True, "freq_mhz": mhz, "targets": targets,
                "labels": list(self.labels), "missing": []}


def _orient(array, rows):
    """Return the map array as (rows, n_targets), transposing when the file stored it the other way."""
    a = np.asarray(array, float)
    if a.ndim == 1:
        return a[:, None]
    if a.shape[0] != rows and a.shape[1] == rows:
        return a.T
    return a


REQUIRED_FILES = ("app_data.mat", "mSOUND_inputs.mat", "SOL_Beams.mat", "SOL_ScalpMaps.mat")


def missing_files(folder):
    """Names of the result files absent from `folder`."""
    return [name for name in REQUIRED_FILES if not (Path(folder) / name).is_file()]
