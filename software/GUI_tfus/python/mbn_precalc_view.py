"""Pre-calculation view of the MBN tool.

Structure of this file:
1. `Job` — runs a function in a background thread with message/progress signals.
2. `PrecalcPanel` — inputs, transducer, scalp mesh and Run. The mesh and the cut below eyes/ears are made
   automatically when the inputs arrive; one click on Run does everything that is still missing.
"""

import os
import threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMenu,
    QProgressBar, QPushButton, QSizePolicy, QSpinBox, QStackedWidget, QToolButton, QVBoxLayout, QWidget,
)

import safety
from mbn_core import matio, precalc
from mbn_core.render import Lines, Mesh
from mbn_scene import PolylineCanvas, SceneWidget
from mbn_style import Card, ghost, muted, problem

DEFAULT_STANDOFF_MM = 3.0  # used when the transducer file gives no standoff_mm
DEFAULT_FOLDER = safety.ROOT / "mbn_simulations" / "Simulation_test_001"


class Job(QThread):
    """Runs `function(job)` in a thread; the function reports through `job.message` and `job.progress`."""

    message = Signal(str)
    progress = Signal(int, int)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, function):
        """Remember the function to run."""
        super().__init__()
        self.function = function
        self.cancelled = threading.Event()

    def run(self):
        """Execute and report the outcome."""
        try:
            self.done.emit(self.function(self))
        except precalc.Cancelled:
            self.failed.emit("Cancelled (finished positions are kept, run again to resume).")
        except Exception as error:  # reported to the operator, not swallowed
            self.failed.emit(f"{type(error).__name__}: {error}")


class Lamp(QLabel):
    """Round indicator (grey, then green when the file is loaded)."""

    def __init__(self):
        """Grey lamp."""
        super().__init__()
        self.setFixedSize(12, 12)
        self.set_on(False)

    def set_on(self, on):
        """Green when on."""
        self.setStyleSheet(f"background: {'#16a34a' if on else '#b0b0b0'}; border-radius: 6px;")


class PrecalcPanel(QWidget):
    """Inputs, transducer, scalp mesh and simulation launcher."""

    finished = Signal(str)  # result folder

    def __init__(self, log_callback=None, transducer_provider=None):
        """Build the panels and the empty state. `transducer_provider()` returns the selected catalog transducer."""
        super().__init__()
        self.setObjectName("page")
        self.log = log_callback or (lambda text: None)
        self.transducer_provider = transducer_provider or (lambda: {})
        self.base_folder = None
        self.folder_auto = True
        self.hmask = self.poro = self.aseg = None
        self.skin = None  # (vertices, faces)
        self.us_faces = None
        self.center = self.nor = None
        self.c_ras = None  # volume centre (RAS mm) written next to the results for the Localite offset
        self.pline = None  # drawn cut, replaces the automatic one
        self.job = None
        self.mesh_pending = False
        self.run_after_mesh = False
        self.last_dir = str(Path.home())
        self._build_ui()
        self.refresh_transducer()

    # =========================================================================
    # 1. Layout
    # =========================================================================

    def _build_ui(self):
        """Left: inputs and transducer; right: mesh preview and Run."""
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)
        body = QHBoxLayout()
        body.setSpacing(10)
        root.addLayout(body, 1)

        left = QVBoxLayout()
        left.addWidget(self._inputs_panel())
        left.addWidget(self._transducer_panel())
        left.addStretch(1)
        holder = QWidget()
        holder.setLayout(left)
        holder.setObjectName("page")
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(10)
        holder.setFixedWidth(310)
        body.addWidget(holder)

        right = QVBoxLayout()
        right.setSpacing(10)
        right.addWidget(self._mesh_panel(), 1)
        right.addWidget(self._run_panel())
        body.addLayout(right, 1)

        self.message = problem(QLabel(""))
        self.message.setWordWrap(True)
        root.addWidget(self.message)

    def _inputs_panel(self):
        """Status of the three input volumes, filled by the data preparation tab."""
        box = Card("Inputs", "indigo")
        grid = QGridLayout(box)
        self.lamps, self.input_labels = [], []
        for row, name in enumerate(("Head mask", "Porosity", "Segmentation")):
            lamp = Lamp()
            label = QLabel("not loaded")
            self.lamps.append(lamp)
            self.input_labels.append(label)
            grid.addWidget(lamp, row, 0)
            grid.addWidget(QLabel(name), row, 1)
            grid.addWidget(label, row, 2)
        button = QToolButton()
        button.setText("Load from .mat files…")
        button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        button.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(button)
        menu.addAction("Head mask…", self.browse_hmask)
        menu.addAction("Porosity…", self.browse_poro)
        menu.addAction("Segmentation…", self.browse_aseg)
        button.setMenu(menu)
        grid.addWidget(button, 3, 0, 1, 3)
        return box

    def _transducer_panel(self):
        """Read-only summary of the transducer selected in the console (same catalog as the safety check)."""
        box = Card("Transducer", "teal")
        column = QVBoxLayout(box)
        self.transducer_label = QLabel("")
        self.transducer_label.setWordWrap(True)
        self.transducer_label.setTextFormat(Qt.RichText)
        column.addWidget(self.transducer_label)
        note = muted(QLabel("Chosen in the transducer card of the console; the list is the safety/transducers folder."))
        note.setWordWrap(True)
        column.addWidget(note)
        return box

    def _mesh_panel(self):
        """Scalp mesh preview with its few settings."""
        box = Card("Scalp positions", "blue")
        column = QVBoxLayout(box)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Edge length [mm]"))
        self.edge_edit = QLineEdit("8")
        self.edge_edit.setFixedWidth(40)
        self.edge_edit.editingFinished.connect(self.edge_changed)
        bar.addWidget(self.edge_edit)
        self.cut_check = QCheckBox("Cut below eyes/ears")
        self.cut_check.setChecked(True)
        self.cut_check.toggled.connect(self.cut_toggled)
        bar.addWidget(self.cut_check)
        self.draw_button = ghost(QPushButton("Draw the cut…", clicked=self.remove_invalid))
        bar.addWidget(self.draw_button)
        self.normals_check = QCheckBox("Show normals")
        self.normals_check.toggled.connect(self.refresh_scene)
        bar.addWidget(self.normals_check)
        bar.addStretch(1)
        column.addLayout(bar)
        self.stack = QStackedWidget()
        self.scene = SceneWidget()
        self.canvas = PolylineCanvas()
        self.canvas.finished.connect(self.polyline_done)
        self.stack.addWidget(self.scene)
        self.stack.addWidget(self.canvas)
        self.stack.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.stack.setMinimumHeight(200)
        column.addWidget(self.stack, 1)
        self.info = muted(QLabel("The mesh is generated as soon as the three inputs are loaded."))
        column.addWidget(self.info)
        return box

    def _run_panel(self):
        """Run panel."""
        box = Card("Run", "amber")
        grid = QGridLayout(box)
        grid.addWidget(QLabel("Parallel processes"), 0, 0, Qt.AlignRight)
        self.workers = QSpinBox()
        self.workers.setRange(1, 128)
        self.workers.setValue(min(10, os.cpu_count() or 4))
        grid.addWidget(self.workers, 0, 1, Qt.AlignLeft)
        grid.addWidget(QLabel("Results folder"), 1, 0, Qt.AlignRight)
        self.folder_edit = QLineEdit(str(DEFAULT_FOLDER))
        self.folder_edit.textEdited.connect(self.folder_typed)
        grid.addWidget(self.folder_edit, 1, 1, 1, 3)
        buttons = QHBoxLayout()
        self.run_button = QPushButton("Run", clicked=self.run)
        self.cancel_button = QPushButton("Cancel", clicked=self.cancel)
        self.cancel_button.setProperty("role", "danger")
        self.cancel_button.setEnabled(False)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setTextVisible(True)
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.progress, 2)
        grid.addLayout(buttons, 2, 0, 1, 4)
        grid.setColumnStretch(3, 1)
        return box

    def say(self, text):
        """Status message."""
        self.message.setText(text)
        self.log("MBN precalc: " + text)

    # =========================================================================
    # 2. Inputs
    # =========================================================================

    def _load_volume(self, name, dtype):
        """Pick a .mat file and return the variable `name` (or the only array in the file) as `dtype`."""
        path, _ = QFileDialog.getOpenFileName(self, f"Select {name} .mat file", self.last_dir, "MAT files (*.mat)")
        if not path:
            return None, ""
        self.last_dir = str(Path(path).parent)
        data = matio.load_mat(path)
        if name in data:
            volume = data[name]
        else:
            arrays = [v for v in data.values() if isinstance(v, np.ndarray) and v.ndim == 3]
            if len(arrays) != 1:
                self.say(f"{path} does not contain a variable named {name}.")
                return None, ""
            volume = arrays[0]
        return np.asarray(volume).astype(dtype), Path(path).name

    def _store(self, attr, lamp, volume, origin=""):
        """Keep a loaded volume; once the head mask is there, build the mesh."""
        if volume is None:
            return
        for other in (self.hmask, self.poro, self.aseg):
            if other is not None and other.shape != volume.shape:
                self.say(f"Volume size {volume.shape} differs from the loaded one {other.shape}.")
                return
        setattr(self, attr, volume)
        self.lamps[lamp].set_on(True)
        self.input_labels[lamp].setText(origin or "loaded")
        if attr == "hmask":  # a new head mask invalidates the mesh
            self.skin = self.us_faces = self.center = self.nor = None
            self.build_mesh()

    def set_inputs(self, hmask, poro, aseg, c_ras=None, folder=None):
        """Receive the three volumes from the data preparation tab (already resliced)."""
        self.hmask = self.poro = self.aseg = None
        self.skin = self.us_faces = self.center = self.nor = self.pline = None
        self.scene.set_items([])
        self.c_ras = None if c_ras is None else np.asarray(c_ras, float)
        if folder:
            self.base_folder, self.folder_auto = Path(folder), True
            self.update_folder()
        for attr, lamp, volume in (("poro", 1, np.asarray(poro, float)), ("aseg", 2, np.asarray(aseg, np.int32)),
                                   ("hmask", 0, np.asarray(hmask, float))):  # head mask last: it starts the mesh
            self._store(attr, lamp, volume, "from data preparation")
        self.say("")

    def browse_hmask(self):
        """Load the head mask."""
        volume, name = self._load_volume("hmask", float)
        self._store("hmask", 0, volume, name)

    def browse_poro(self):
        """Load the porosity."""
        volume, name = self._load_volume("poro", float)
        self._store("poro", 1, volume, name)

    def browse_aseg(self):
        """Load the segmentation."""
        volume, name = self._load_volume("aseg", np.int32)
        self._store("aseg", 2, volume, name)
        if volume is not None and self.skin is not None:
            self.apply_cut()

    # =========================================================================
    # 3. Transducer
    # =========================================================================

    def transducer_params(self):
        """[focal mm, aperture mm, stand-off mm, frequency kHz] of the selected catalog transducer, or None."""
        td = self.transducer_provider() or {}
        if not td.get("focal_mm") or not td.get("aperture_mm") or not td.get("f0_mhz"):
            return None
        standoff = td.get("standoff_mm")
        return (td["focal_mm"], td["aperture_mm"], DEFAULT_STANDOFF_MM if standoff is None else standoff,
                td["f0_mhz"] * 1000.0)

    def refresh_transducer(self):
        """Show the transducer currently selected in the console."""
        td = self.transducer_provider() or {}
        params = self.transducer_params()
        if params is None:
            self.transducer_label.setText("<b>No usable transducer</b><br>It needs focal_mm, aperture_mm and f0_mhz "
                                          "in its JSON file.")
        else:
            default = " (default)" if td.get("standoff_mm") is None else ""
            self.transducer_label.setText(
                f"<b>{td['name']}</b><br>focal distance {params[0]:g} mm<br>aperture {params[1]:g} mm<br>"
                f"stand-off {params[2]:g} mm{default}<br>frequency {params[3]:g} kHz")
        self.update_folder()

    def showEvent(self, event):
        """The selection may have changed in the console while this tab was hidden."""
        self.refresh_transducer()
        super().showEvent(event)

    def folder_typed(self, _text):
        """A hand-typed results folder is no longer replaced automatically."""
        self.folder_auto = False

    def update_folder(self):
        """Results folder named after the subject and the transducer, unless the user typed one."""
        if self.base_folder is None or not self.folder_auto:
            return
        name = (self.transducer_provider() or {}).get("name") or "transducer"
        slug = "".join(c.lower() if c.isalnum() else "_" for c in name).strip("_")
        self.folder_edit.setText(str(self.base_folder / f"simulation_{slug}"))

    # =========================================================================
    # 4. Mesh (automatic)
    # =========================================================================

    def build_mesh(self):
        """Scalp mesh from the head mask in a background job; the cut is applied when it is done."""
        if self.hmask is None:
            return
        if self.job is not None and self.job.isRunning():
            self.mesh_pending = True  # redo once the current job is over
            return
        try:
            edge = float(self.edge_edit.text())
        except ValueError:
            self.say("Edge length must be a number.")
            return
        self.info.setText("Generating the scalp mesh…")
        self.run_button.setEnabled(False)
        hmask = self.hmask

        def work(job):
            """Isosurface + remeshing."""
            return precalc.generate_head_mesh(hmask, edge, log=job.message.emit)

        self.start_job(work, self.mesh_done)

    def mesh_done(self, mesh):
        """Store the mesh and cut it."""
        self.job.wait(3000)  # the worker has emitted its result: let it finish before reusing `job`
        self.skin = mesh
        self.run_button.setEnabled(True)
        self.apply_cut()
        if self.mesh_pending:
            self.mesh_pending = False
            self.skin = None
            self.build_mesh()
        elif self.run_after_mesh:
            self.run_after_mesh = False
            self.run()

    def edge_changed(self):
        """New edge length: rebuild the mesh."""
        if self.hmask is not None:
            self.skin = None
            self.build_mesh()

    def current_cut(self):
        """Cut line in use: the drawn one, the automatic one, or none."""
        if self.pline is not None:
            return self.pline
        if self.cut_check.isChecked() and self.aseg is not None:
            return precalc.auto_cut_polyline(self.aseg)
        return None

    def cut_toggled(self, _on):
        """Automatic cut switched on or off (a drawn cut is dropped)."""
        self.pline = None
        if self.skin is not None:
            self.apply_cut()

    def apply_cut(self):
        """Cut below the line and recompute centres and normals."""
        if self.skin is None:
            return
        vertices, faces = self.skin
        self.us_faces, self.center, self.nor = precalc.scalp_geometry(vertices, faces, self.current_cut())
        kind = "drawn cut" if self.pline is not None else ("automatic cut" if self.cut_check.isChecked() else "no cut")
        advice = "" if 1000 <= len(self.us_faces) <= 4000 else "  (outside the recommended 1000-4000: change the edge length)"
        self.info.setText(f"{len(self.us_faces)} positions, {kind}{advice}")
        self.refresh_scene(fit=True)

    def remove_invalid(self):
        """Draw a polyline in the (x, z) plane; faces below it are removed."""
        if self.skin is None:
            self.say("The mesh is not ready yet.")
            return
        self.canvas.start(*self.skin)
        self.stack.setCurrentWidget(self.canvas)

    def polyline_done(self, polyline):
        """Apply (or drop) the drawn polyline."""
        self.stack.setCurrentWidget(self.scene)
        if polyline is None:
            return
        self.pline = polyline
        self.apply_cut()

    def refresh_scene(self, *_, fit=False):
        """Draw the scalp patch and, optionally, its normals."""
        if self.skin is None:
            return
        vertices = self.skin[0]
        items = [Mesh(vertices, self.us_faces, np.array([0.9, 1.0, 0.99]), alpha=0.9)]
        if self.normals_check.isChecked() and self.center is not None:
            tips = self.center + self.nor * 0.008
            items.append(Lines(np.stack([self.center, tips], axis=1), (0.85, 0, 0), 1.0))
        self.scene.set_items(items)
        if fit:
            self.scene.camera.az, self.scene.camera.el = 30, 0
            self.scene.fit(vertices)

    def start_job(self, work, done):
        """Run `work` in a thread and route its signals."""
        self.job = Job(work)
        self.job.message.connect(self.say)
        self.job.progress.connect(self.set_progress)
        self.job.done.connect(done)
        self.job.failed.connect(self.job_failed)
        self.job.start()

    def job_failed(self, text):
        """Report a failed or cancelled job and re-enable the buttons."""
        self.say(text)
        self.run_after_mesh = False
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)

    # =========================================================================
    # 5. Run
    # =========================================================================

    def run(self):
        """Run everything still missing (mesh, cut) then the pre-calculation, in a background job."""
        if self.hmask is None or self.poro is None or self.aseg is None:
            self.say("Load the inputs first: run the Data preparation tab, or use 'Load from .mat files…'.")
            return
        if self.job is not None and self.job.isRunning():
            return
        if self.skin is None:
            self.run_after_mesh = True
            self.build_mesh()
            return
        params = self.transducer_params()
        if params is None:
            self.say("The selected transducer has no focal distance, aperture or frequency.")
            return
        if self.us_faces is None or len(self.us_faces) == 0:
            self.say("No scalp positions: check the cut.")
            return
        folder = Path(self.folder_edit.text().strip())
        if folder.exists():
            self.say(f"Using existing results folder {folder}: finished positions are reused.")
        inputs = precalc.PrecalcInputs(
            hmask=self.hmask, poro=self.poro, aseg=self.aseg, skin_vertices=self.skin[0], skin_faces=self.skin[1],
            us_faces=self.us_faces, center=self.center, nor=self.nor, transd_params=params, polyline=self.current_cut(),
            edge_length=float(self.edge_edit.text() or 8))
        workers = self.workers.value()
        centre = self.c_ras
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress.setValue(0)

        def work(job):
            """Whole pipeline."""
            precalc.run_precalc(inputs, folder, workers=workers, log=job.message.emit,
                                progress=job.progress.emit, cancel=job.cancelled.is_set)
            if centre is not None:
                matio.save_mat(Path(folder) / "localite_offset.mat", {"c_ras": centre.reshape(1, 3)})
            return str(folder)

        self.start_job(work, self.run_done)

    def set_progress(self, done, total):
        """Progress bar of the position loop."""
        self.progress.setValue(int(100 * done / max(total, 1)))
        self.progress.setFormat(f"{done}/{total}")

    def run_done(self, folder):
        """Finished: re-enable and tell the owner of the panel."""
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.say(f"Finished. Results in {folder}")
        self.finished.emit(folder)

    def cancel(self):
        """Ask the running job to stop."""
        if self.job is not None:
            self.job.cancelled.set()
            self.say("Cancelling...")

    def shutdown(self):
        """Stop any running job before closing."""
        if self.job is not None and self.job.isRunning():
            self.job.cancelled.set()
            self.job.wait(5000)
