"""From a raw T1 MRI to the three MBN inputs (head mask, porosity, segmentation), stage by stage.

Stages (each one is cached in the subject folder and can be re-run on its own):
    load      read the raw MRI (NIfTI or DICOM folder)
    conform   resample to 256^3 voxels of 1 mm, orientation LIA (what `mri_convert --conform` does)
    segment   SAMSEG (FreeSurfer, run inside WSL) or an existing seg.nii
    porosity  bone porosity from the skull label (uniform) or an existing poro.nii
    hmask     head mask (closing, hole filling, smoothing)
    export    reslice for the MBN viewers and write the .mat inputs plus the volume centre
"""

import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from . import imaging, matio
from .precalc import Cancelled

STAGES = ("load", "conform", "segment", "porosity", "hmask", "export")
STAGE_TITLES = {"load": "Raw MRI", "conform": "Conform 256³ · 1 mm", "segment": "Segmentation (SAMSEG)",
                "porosity": "Bone porosity", "hmask": "Head mask", "export": "MBN inputs"}
SKULL_LABEL = 165
FILES = {"conform": "T1.nii", "segment": "seg.nii", "porosity": "poro.nii", "hmask": "hmask.nii"}
INPUTS = "mbn_inputs"
BRAIN_LABELS = (2, 41, 10, 49)

# Segmentation colours (R, G, B) for the labels SAMSEG produces; anything else gets a hashed colour.
LABEL_COLOURS = {
    2: (245, 245, 245), 3: (205, 62, 78), 4: (120, 18, 134), 5: (196, 58, 250), 7: (220, 248, 164),
    8: (230, 148, 34), 10: (0, 118, 14), 11: (122, 186, 220), 12: (236, 13, 176), 13: (12, 48, 255),
    14: (204, 182, 142), 15: (42, 204, 164), 16: (119, 159, 176), 17: (220, 216, 20), 18: (103, 255, 255),
    24: (60, 60, 60), 26: (255, 165, 0), 28: (165, 42, 42), 30: (160, 32, 240), 31: (0, 200, 200),
    77: (200, 70, 255), 85: (234, 169, 30), 165: (230, 215, 170), 258: (230, 140, 120), 259: (80, 120, 255)}
for _left, _right in ((2, 41), (3, 42), (4, 43), (5, 44), (7, 46), (8, 47), (10, 49), (11, 50), (12, 51), (13, 52),
                      (17, 53), (18, 54), (26, 58), (28, 60), (30, 62), (31, 63)):
    LABEL_COLOURS[_right] = LABEL_COLOURS[_left]


def label_lookup(maximum=300):
    """(maximum+1, 3) uint8 colour table indexed by label value."""
    table = np.zeros((maximum + 1, 3), np.uint8)
    for label in range(1, maximum + 1):
        rng = np.random.default_rng(label)
        table[label] = rng.integers(60, 230, 3)
    for label, colour in LABEL_COLOURS.items():
        if label <= maximum:
            table[label] = colour
    table[0] = 0
    return table


# =============================================================================
# 1. Image operations
# =============================================================================

def volume_centre(affine, shape):
    """Scanner RAS (mm) of the volume centre, the `c_ras` of FreeSurfer."""
    return (np.asarray(affine, float) @ np.append(np.asarray(shape[:3]) / 2.0, 1.0))[:3]


def grid_centre(affine, shape):
    """RAS (mm) of the geometric centre of the voxel grid: the offset subtracted from Localite coordinates."""
    return (np.asarray(affine, float) @ np.append((np.asarray(shape[:3]) - 1) / 2.0, 1.0))[:3]


def conformed_affine(c_ras, size=256):
    """Voxel-to-RAS matrix of a FreeSurfer conformed volume (LIA, 1 mm) centred on `c_ras`."""
    half = size / 2.0
    return np.array([[-1, 0, 0, half + c_ras[0]], [0, 0, 1, -half + c_ras[1]], [0, -1, 0, half + c_ras[2]],
                     [0, 0, 0, 1.0]])


def conform(data, affine, size=256, upper=99.99):
    """Resample to `size`³ voxels of 1 mm in LIA orientation (trilinear), intensities scaled to uint8."""
    data = np.asarray(data, np.float32)
    target = conformed_affine(volume_centre(affine, data.shape), size)
    matrix = np.linalg.inv(affine) @ target
    out = ndi.affine_transform(data, matrix[:3, :3], matrix[:3, 3], output_shape=(size,) * 3, order=1,
                               mode="constant", cval=float(data.min()), prefilter=False)
    low = float(out.min())
    positive = out[out > low]
    high = float(np.percentile(positive, upper)) if positive.size else low + 1.0
    scaled = np.clip((out - low) / max(high - low, 1e-6), 0, 1) * 255.0
    return np.rint(scaled).astype(np.uint8), target


def uniform_porosity(seg):
    """Option 1 of the MBN README: bone everywhere in the SAMSEG skull label, porosity 1 elsewhere."""
    return 1.0 - (np.asarray(seg) == SKULL_LABEL).astype(np.float64)


def head_mask(seg, radius=5):
    """Head mask of the README: closing with a ball, hole filling slice by slice, box smoothing."""
    inside = np.asarray(seg) > 0
    dilated = ndi.distance_transform_edt(~inside) <= radius
    closed = ndi.distance_transform_edt(dilated) > radius
    for k in range(closed.shape[2]):
        closed[:, :, k] = ndi.binary_fill_holes(closed[:, :, k])
    return ndi.uniform_filter(closed.astype(np.float64), size=3, mode="constant") > 0.5


def reslice(volume):
    """`reslice_.m`: permute [1 3 2] then flip the last axis, the layout of the MBN viewers."""
    return np.ascontiguousarray(np.transpose(volume, (0, 2, 1))[:, :, ::-1])


# =============================================================================
# 2. SAMSEG through WSL
# =============================================================================

def windows_to_wsl(path):
    """C:\\a\\b -> /mnt/c/a/b."""
    path = Path(path).resolve()
    drive = path.drive.rstrip(":").lower()
    return "/mnt/" + drive + "/" + "/".join(path.parts[1:])


def _wsl(args, **kwargs):
    return subprocess.run(["wsl.exe", *args], capture_output=True, **kwargs)


def wsl_distros():
    """Names of the installed WSL distributions (empty when WSL is not available)."""
    try:
        result = _wsl(["-l", "-q"], timeout=20)
    except (OSError, subprocess.SubprocessError):
        return []
    text = result.stdout.decode("utf-16-le", "ignore") if b"\0" in result.stdout else result.stdout.decode("utf-8", "ignore")
    return [line.strip().strip("\ufeff") for line in text.splitlines() if line.strip()]


FIND_SCRIPT = """\
for d in "$FREESURFER_HOME" /usr/local/freesurfer/* "$HOME"/freesurfer*/root/usr/local/freesurfer/* "$HOME"/freesurfer*; do
  if [ -x "$d/bin/samseg" ]; then echo "$d"; exit 0; fi
done
exit 1
"""


def _script_file(text):
    """Write a bash script (LF endings) to a temporary file and return its WSL path and Windows path."""
    handle = tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False, newline="\n", encoding="utf-8")
    handle.write(text)
    handle.close()
    return windows_to_wsl(handle.name), Path(handle.name)


def find_samseg():
    """(distro, freesurfer home) of the first WSL distribution that has SAMSEG, or None."""
    for distro in wsl_distros():
        wsl_path, windows_path = _script_file(FIND_SCRIPT)
        try:
            result = _wsl(["-d", distro, "--", "bash", wsl_path], timeout=60)
        except (OSError, subprocess.SubprocessError):
            continue
        finally:
            windows_path.unlink(missing_ok=True)
        home = result.stdout.decode("utf-8", "ignore").replace("\0", "").strip()
        if result.returncode == 0 and home:
            return distro, home
    return None


def run_samseg(t1_path, seg_out, distro, freesurfer_home, threads=6, log=print, cancel=None):
    """Run SAMSEG on a conformed T1 inside WSL and copy `seg.nii` (and the talairach transform) back."""
    seg_out = Path(seg_out)
    work = f"$HOME/.mbn_samseg/{seg_out.parent.name}"
    script = f"""\
set -e
export FREESURFER_HOME="{freesurfer_home}"
export SUBJECTS_DIR="$FREESURFER_HOME/subjects"
if [ -z "$FS_LICENSE" ]; then
  for f in "$FREESURFER_HOME/license.txt" "$HOME/license.txt" "$HOME/.license"; do [ -f "$f" ] && export FS_LICENSE="$f" && break; done
fi
for d in "$HOME"/fs_libs/root/usr/lib/x86_64-linux-gnu; do [ -d "$d" ] && export LD_LIBRARY_PATH="$d:$LD_LIBRARY_PATH"; done
export PATH="$FREESURFER_HOME/bin:$PATH"
W="{work}"
rm -rf "$W"; mkdir -p "$W/out"
cp "{windows_to_wsl(t1_path)}" "$W/T1.nii"
cd "$W"
# SAMSEG may fail at its very last step (saving the warp field needs a library that is not always installed):
# the segmentation is written before that, so it is the result file that decides.
set +e
samseg --i T1.nii --o "$W/out" --threads {int(threads)}
set -e
[ -f "$W/out/seg.mgz" ] || {{ echo "samseg produced no seg.mgz"; exit 1; }}
mri_convert "$W/out/seg.mgz" "$W/out/seg.nii"
cp "$W/out/seg.nii" "{windows_to_wsl(seg_out)}"
cp "$W/out/samseg.talairach.xfm" "{windows_to_wsl(seg_out.parent)}/samseg.talairach.xfm" || true
echo SAMSEG_DONE
"""
    wsl_path, windows_path = _script_file(script)
    process = subprocess.Popen(["wsl.exe", "-d", distro, "--", "bash", wsl_path], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, bufsize=0)
    stop = threading.Event()

    def watch():
        while not stop.is_set():
            if cancel is not None and cancel():
                process.terminate()
                _wsl(["-d", distro, "--", "pkill", "-f", "samseg"])
                return
            time.sleep(0.5)

    threading.Thread(target=watch, daemon=True).start()
    done = False
    buffer = b""
    try:
        while True:
            chunk = process.stdout.read(1024)
            if not chunk:
                break
            buffer += chunk
            *lines, buffer = buffer.replace(b"\r", b"\n").split(b"\n")
            for line in lines:
                text = line.decode("utf-8", "ignore").replace("\0", "").strip()
                if text:
                    done = done or text == "SAMSEG_DONE"
                    log("samseg: " + text[:200])
    finally:
        stop.set()
        process.wait()
        windows_path.unlink(missing_ok=True)
    if cancel is not None and cancel():
        raise Cancelled()
    if not done or not seg_out.is_file():
        raise RuntimeError("SAMSEG did not finish (see the log above).")
    return seg_out


# =============================================================================
# 3. Pipeline
# =============================================================================

class Prep:
    """Holds the volumes of one subject and runs the stages; every volume lives as a NIfTI in `folder`."""

    def __init__(self, folder, log=print, progress=None, cancel=None):
        """`folder` receives T1.nii, seg.nii, poro.nii, hmask.nii and mbn_inputs/."""
        self.folder = Path(folder)
        self.log = log
        self.progress = progress or (lambda *_: None)
        self.cancel = cancel or (lambda: False)
        self.raw = self.raw_affine = None
        self.raw_source = ""
        self.t1 = self.affine = None
        self.seg = self.poro = self.hmask = None
        self.c_ras = None
        self.reports = {}
        self.times = {}

    # --- helpers -------------------------------------------------------------

    def path(self, stage):
        """File written by a stage."""
        return self.folder / FILES[stage]

    def check(self):
        """Raise when the operator asked to stop."""
        if self.cancel():
            raise Cancelled()

    def report(self, stage, **fields):
        """Store the figures shown next to a stage."""
        self.reports[stage] = fields
        return fields

    # --- stages ----------------------------------------------------------------

    def load(self, source):
        """Read the raw MRI (NIfTI file or DICOM folder)."""
        data, affine, kind = imaging.load_mri(source)
        self.raw, self.raw_affine, self.raw_source = np.asarray(data), affine, str(source)
        voxel = np.linalg.norm(affine[:3, :3], axis=0)
        fov = voxel * np.array(data.shape[:3])
        warnings = []
        if np.ptp(voxel) > 0.3 * voxel.mean():
            warnings.append("anisotropic voxels: the resampled image will be blurred along the thick axis")
        if voxel.max() > 2.5:
            warnings.append("voxels larger than 2.5 mm: a 3D T1 of 1 mm or better is expected")
        if fov.min() < 140:
            warnings.append("field of view under 14 cm: the head is probably cropped")
        return self.report("load", kind=kind, size=tuple(int(n) for n in data.shape[:3]),
                           voxel=tuple(round(float(v), 3) for v in voxel), orientation=imaging.orientation_code(affine),
                           warnings=warnings)

    def conform_stage(self, redo=True):
        """Conformed T1 (uint8, 256³, LIA)."""
        file = self.path("conform")
        if not redo and file.is_file():
            self.t1, self.affine = imaging.read_nifti(file)
            self.c_ras = grid_centre(self.affine, self.t1.shape)
            return self.report("conform", cached=True, c_ras=self.c_ras.round(2).tolist(), warnings=[])
        if self.raw is None:
            raise RuntimeError("Load a raw MRI first.")
        self.t1, self.affine = conform(self.raw, self.raw_affine)
        self.c_ras = grid_centre(self.affine, self.t1.shape)
        self.folder.mkdir(parents=True, exist_ok=True)
        imaging.write_nifti(file, self.t1, self.affine)
        covered = float(np.mean(self.t1 > 0))
        return self.report("conform", cached=False, c_ras=self.c_ras.round(2).tolist(), file=file.name,
                           warnings=[] if covered > 0.02 else ["the conformed volume is almost empty"])

    def segment_stage(self, existing=None, threads=6, redo=True):
        """Segmentation volume: an existing seg.nii (copied in) or a SAMSEG run."""
        file = self.path("segment")
        self.folder.mkdir(parents=True, exist_ok=True)
        if existing:
            if Path(existing).resolve() != file.resolve():
                shutil.copyfile(existing, file)
            origin = "existing file"
        elif not redo and file.is_file():
            origin = "cached"
        else:
            if self.t1 is None:
                raise RuntimeError("Conform the T1 first.")
            found = find_samseg()
            if found is None:
                raise RuntimeError("SAMSEG not found: it needs WSL with FreeSurfer 7+ installed. Run it elsewhere "
                                   "and give the resulting seg.nii as an existing segmentation.")
            self.log(f"SAMSEG: {found[1]} in WSL ({found[0]}), this takes about 10 minutes.")
            run_samseg(self.path("conform"), file, found[0], found[1], threads, self.log, self.cancel)
            origin = "SAMSEG"
        seg, affine = imaging.read_nifti(file)
        seg = np.rint(seg).astype(np.int32)
        warnings = []
        if self.affine is not None and seg.shape != self.t1.shape:
            raise RuntimeError(f"seg.nii is {seg.shape} but the conformed T1 is {self.t1.shape}: "
                               "the segmentation must be computed on this conformed T1.")
        if self.affine is not None and not np.allclose(affine, self.affine, atol=0.5):
            warnings.append("seg.nii does not share the grid of the conformed T1 (different header)")
        if self.affine is None:
            self.affine = affine
            self.c_ras = grid_centre(affine, seg.shape)
        self.seg = seg
        labels, counts = np.unique(seg, return_counts=True)
        skull = int(counts[labels == SKULL_LABEL].sum())
        brain = int(sum(counts[labels == b].sum() for b in BRAIN_LABELS))
        if skull == 0:
            warnings.append(f"no skull label ({SKULL_LABEL}) in the segmentation: porosity cannot be derived")
        if brain == 0:
            warnings.append("no white matter / thalamus labels found")
        return self.report("segment", origin=origin, labels=int((labels > 0).sum()), skull_voxels=skull,
                           brain_voxels=brain, warnings=warnings)

    def porosity_stage(self, existing=None, redo=True):
        """Porosity volume: uniform bone in the skull label, or an existing poro.nii (pCT, mri-to-ct)."""
        if self.seg is None:
            raise RuntimeError("Run the segmentation first.")
        file = self.path("porosity")
        if existing:
            poro, _ = imaging.read_nifti(existing)
            poro = np.clip(np.asarray(poro, np.float64), 0, 1)
            if poro.shape != self.seg.shape:
                raise RuntimeError(f"Porosity is {poro.shape}, segmentation is {self.seg.shape}.")
            origin = "existing file"
        elif not redo and file.is_file() and imaging.read_nifti(file)[0].shape == self.seg.shape:
            poro = np.clip(np.asarray(imaging.read_nifti(file)[0], np.float64), 0, 1)
            origin = "cached"
        else:
            poro, origin = uniform_porosity(self.seg), "uniform bone in the skull label"
        self.poro = poro
        if origin != "cached":
            imaging.write_nifti(file, poro.astype(np.float32), self.affine)
        skull = self.seg == SKULL_LABEL
        brain = np.isin(self.seg, BRAIN_LABELS)
        warnings = []
        low = poro < 0.9
        inside = float(np.mean(skull[low])) if low.any() else 0.0
        if low.any() and inside < 0.5:
            warnings.append(f"only {inside:.0%} of the low-porosity voxels lie in the skull label: "
                            "the porosity may not be aligned with the segmentation")
        return self.report("porosity", origin=origin, skull_voxels=int(skull.sum()),
                           mean_in_skull=round(float(poro[skull].mean()), 3) if skull.any() else None,
                           mean_in_brain=round(float(poro[brain].mean()), 3) if brain.any() else None,
                           warnings=warnings)

    def hmask_stage(self):
        """Head mask."""
        if self.seg is None:
            raise RuntimeError("Run the segmentation first.")
        self.hmask = head_mask(self.seg)
        imaging.write_nifti(self.path("hmask"), self.hmask.astype(np.uint8), self.affine)
        volume_ml = float(self.hmask.sum()) / 1000.0
        warnings = [] if 1000 < volume_ml < 4000 else [f"head volume {volume_ml:.0f} mL looks unusual"]
        return self.report("hmask", volume_ml=round(volume_ml, 0), voxels=int(self.hmask.sum()), warnings=warnings)

    def export_stage(self):
        """Resliced .mat files and the volume centre, ready for the pre-calculation."""
        if self.seg is None or self.poro is None or self.hmask is None:
            raise RuntimeError("Run the previous stages first.")
        out = self.folder / INPUTS
        out.mkdir(parents=True, exist_ok=True)
        matio.save_mat(out / "poro_resliced.mat", {"poro": reslice(self.poro)})
        matio.save_mat(out / "aseg_resliced.mat", {"aseg": reslice(self.seg).astype(np.int16)})
        matio.save_mat(out / "hmask_resliced.mat", {"hmask": reslice(self.hmask).astype(np.uint8)})
        matio.save_mat(out / "localite_offset.mat", {"c_ras": np.asarray(self.c_ras, float).reshape(1, 3)})
        return self.report("export", folder=str(out), warnings=[])

    def inputs(self):
        """Paths of the three .mat files for the pre-calculation view."""
        out = self.folder / INPUTS
        return {"hmask": out / "hmask_resliced.mat", "poro": out / "poro_resliced.mat",
                "aseg": out / "aseg_resliced.mat", "offset": out / "localite_offset.mat"}

    # --- everything ------------------------------------------------------------

    def run(self, source=None, existing_seg=None, existing_poro=None, threads=6, redo=False, stages=STAGES,
            stage_callback=None, redo_poro=False):
        """Run the chosen stages in order, reusing the cached ones unless `redo`. Returns the reports."""
        for number, stage in enumerate(stages):
            self.check()
            started = time.time()
            if stage_callback:
                stage_callback(stage, "running")
            self.progress(number, len(stages))
            if stage == "load":
                if source:
                    self.load(source)
                elif self.raw is None and not self.path("conform").is_file():
                    if not existing_seg:
                        raise RuntimeError("Choose the raw MRI (NIfTI file or DICOM folder).")
            elif stage == "conform":
                if self.raw is None and source:
                    self.load(source)
                if self.raw is None and self.path("conform").is_file():
                    self.conform_stage(redo=False)
                elif self.raw is not None:
                    self.conform_stage(redo=redo or not self.path("conform").is_file())
            elif stage == "segment":
                if self.t1 is None and self.path("conform").is_file():
                    self.t1, self.affine = imaging.read_nifti(self.path("conform"))
                self.segment_stage(existing_seg, threads, redo=redo)
            elif stage == "porosity":
                self.porosity_stage(existing_poro, redo=redo or redo_poro or bool(existing_seg))
            elif stage == "hmask":
                self.hmask_stage()
            elif stage == "export":
                self.export_stage()
            self.times[stage] = time.time() - started
            if stage_callback:
                stage_callback(stage, "done")
        self.progress(len(stages), len(stages))
        return self.reports


def load_cached(prep):
    """Fill a `Prep` from the files already in its folder (conformed T1, seg, porosity, head mask)."""
    if prep.path("conform").is_file():
        prep.t1, prep.affine = imaging.read_nifti(prep.path("conform"))
    if prep.path("segment").is_file():
        seg, affine = imaging.read_nifti(prep.path("segment"))
        prep.seg = np.rint(seg).astype(np.int32)
        prep.affine = affine if prep.affine is None else prep.affine
    if prep.path("porosity").is_file():
        prep.poro = np.asarray(imaging.read_nifti(prep.path("porosity"))[0], np.float64)
    if prep.path("hmask").is_file():
        prep.hmask = imaging.read_nifti(prep.path("hmask"))[0] > 0
    if prep.affine is not None:
        shape = (prep.t1 if prep.t1 is not None else prep.seg).shape
        prep.c_ras = grid_centre(prep.affine, shape)
    return prep
