"""Planning view of the MBN tool (port of nav_GUI.mlapp): scalp maps, nuclei, beam, transducer, camera streaming.

Structure of this file:
1. `NavPanel` — widgets laid out like the MATLAB app, state, scene building.
2. Event handlers (load folder, display, pick, view buttons, visibility, streaming, save figures).
"""

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QInputDialog, QLabel, QPushButton,
    QSizePolicy, QVBoxLayout, QWidget,
)

from mbn_core import ATLAS_LABELS, results, streaming
from mbn_core.render import Lines, Mesh, Points, parula
from mbn_scene import BarChart, SceneWidget
from mbn_style import Card, ghost, muted, problem

NUCLEI_ITEMS = [label.replace("_", " ") for label in ATLAS_LABELS]
CHECKBOX_TEXT = ["Thalam.", "Caudate", "Putamen", "Pallidum", "Hippocamp.", "Amygdala", "Accumbens ", "Ventral DC"]
CYAN = (0.0, 1.0, 1.0)
GRAY = (0.5, 0.5, 0.5)
TEAL = "#0e9aa7"


def beam_colormap():
    """The 64-colour map of the MATLAB app (C1, C2, C3) as an (64, 3) array."""
    c1 = np.concatenate([np.linspace(0.04, 1, 25), np.ones(64 - 25)])
    c2 = np.concatenate([np.zeros(25), np.linspace(0, 1, 25), np.ones(64 - 50)])
    c3 = np.concatenate([np.zeros(50), np.linspace(0, 1, 64 - 50)])
    return np.column_stack([c1, c2, c3])


def unique_edges(faces):
    """Unique undirected edges of a triangle list as (k, 2)."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [0, 2]]]), axis=1)
    return np.unique(edges, axis=0)


def dashed(start, end, count=40):
    """Dashed segment between two points as a (k, 2, 3) array."""
    t = np.linspace(0, 1, 2 * count + 1)
    points = start[None, :] + (end - start)[None, :] * t[:, None]
    return np.stack([points[0:-1:2], points[1::2]], axis=1)


class NavPanel(QWidget):
    """Neuronavigation planning view."""

    loaded = Signal(object)  # Results or None

    def __init__(self, log_callback=None):
        """Build the controls (same groups and labels as nav_GUI) and the empty views."""
        super().__init__()
        self.setObjectName("page")
        self.log = log_callback or (lambda text: None)
        self.res = None
        self.nucleus = 0
        self.transd_pos = 0
        self.best_pos = 0
        self.plot_nuc = np.zeros(16, bool)
        self.beam_cmap = beam_colormap()
        self.stream = None
        self.stream_name = ""
        self.stream_pos = -1
        self.timer = QTimer(self, interval=20, timeout=self.poll_stream)
        self.nuc_meshes = []
        self.scalp = []
        self.perimeters = []
        self.head_lines = None
        self.beam_meshes = []
        self.transd_items = []
        self._build_ui()
        self.set_enabled_results(False)

    # =========================================================================
    # 1. Layout
    # =========================================================================

    def _build_ui(self):
        """Left control cards and right (power bars + 3D scene), drawn like the console cards."""
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)
        body = QHBoxLayout()
        body.setSpacing(10)
        root.addLayout(body, 1)

        holder = QWidget()
        holder.setObjectName("page")
        left = QVBoxLayout(holder)
        left.setContentsMargins(0, 0, 8, 0)
        left.setSpacing(6)
        body.addWidget(holder)

        def card_column(title, tone):
            """Add a titled card to the left column; returns its layout."""
            box = Card(title, tone)
            column = QVBoxLayout(box)
            column.setSpacing(3)
            left.addWidget(box)
            return column

        column = card_column("Load / save data", "indigo")
        self.folder_button = QPushButton("Select pre-calculation folder", clicked=self.select_folder)
        self.nucleus_box = QComboBox()
        self.nucleus_box.addItems(NUCLEI_ITEMS)
        self.nucleus_box.currentIndexChanged.connect(self.nucleus_changed)
        self.save_button = ghost(QPushButton("Save figures", clicked=self.save_figures))
        for number, widget in ((1, self.folder_button), (2, self.nucleus_box)):
            row = QHBoxLayout()
            step = muted(QLabel(f"Step {number}"))
            step.setFixedWidth(46)
            row.addWidget(step)
            row.addWidget(widget, 1)
            if number == 2:
                row.addWidget(self.save_button)
            column.addLayout(row)

        column = card_column("Navigate", "teal")
        row = QHBoxLayout()
        row.addWidget(muted(QLabel("Manual")))
        self.best_button = QPushButton("Go to best position", clicked=self.go_to_best)
        row.addWidget(self.best_button, 1)
        column.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(muted(QLabel("Camera")))
        self.localite_button = ghost(QPushButton("Localite", clicked=self.start_localite))
        self.brainsight_button = ghost(QPushButton("Brainsight", clicked=self.start_brainsight))
        self.stop_button = ghost(QPushButton("Stop", clicked=self.stop_stream))
        for widget in (self.localite_button, self.brainsight_button, self.stop_button):
            row.addWidget(widget)
        column.addLayout(row)

        column = card_column("Display", "blue")
        grid = QGridLayout()
        self.head_check = QCheckBox("Head mesh")
        self.beam_check = QCheckBox("Beam")
        self.beam_check.setChecked(True)
        self.left_check = QCheckBox("Scalp map (left)")
        self.left_check.setChecked(True)
        self.right_check = QCheckBox("Scalp map (right)")
        self.right_check.setChecked(True)
        for index, box in enumerate((self.head_check, self.beam_check, self.left_check, self.right_check)):
            grid.addWidget(box, 0, index)
        column.addLayout(grid)
        self.head_check.toggled.connect(self.update_head_vis)
        self.beam_check.toggled.connect(self.update_beam_vis)
        self.left_check.toggled.connect(self.update_scalpmap_vis)
        self.right_check.toggled.connect(self.update_scalpmap_vis)

        views = QGridLayout()
        self.view_buttons = []
        for index, (text, az, el) in enumerate((
            ("Left", 180, 0), ("Top", 270, 90), ("Right", 0, 0), ("Front", 90, 0), ("Bottom", -90, -90),
            ("Back", -90, 0), ("Oblique left", 140, 10), ("Oblique right", 50, 10),
        )):
            button = ghost(QPushButton(text))
            button.clicked.connect(lambda _=False, a=az, e=el: self.scene.set_view(a, e))
            views.addWidget(button, index // 4, index % 4)
            self.view_buttons.append(button)
        column.addLayout(views)

        column = card_column("Nuclei visibility", "cyan")
        grid = QGridLayout()
        self.nuc_checks = []
        for side, prefix in enumerate(("L", "R")):
            for k, text in enumerate(CHECKBOX_TEXT):
                box = QCheckBox(f"{prefix} {text.strip()}")
                box.toggled.connect(lambda state, i=side * 8 + k: self.nucleus_toggled(i, state))
                grid.addWidget(box, k % 4, side * 2 + k // 4)
                self.nuc_checks.append(box)
        column.addLayout(grid)
        row = QHBoxLayout()
        self.all_left = QCheckBox("All left")
        self.all_right = QCheckBox("All right")
        self.all_left.toggled.connect(lambda state: self.select_side(0, state))
        self.all_right.toggled.connect(lambda state: self.select_side(1, state))
        row.addWidget(self.all_left)
        row.addWidget(self.all_right)
        column.addLayout(row)
        left.addStretch(1)
        holder.setFixedWidth(max(300, holder.minimumSizeHint().width()))

        right = QHBoxLayout()
        right.setSpacing(10)
        body.addLayout(right, 1)
        scene_card = Card("Scalp map and beam", "slate")
        scene_column = QVBoxLayout(scene_card)
        scene_column.setContentsMargins(0, 0, 0, 0)
        self.scene = SceneWidget()
        self.scene.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.scene.setMinimumHeight(200)
        self.scene.picked.connect(self.on_pick)
        scene_column.addWidget(self.scene, 1)
        right.addWidget(scene_card, 1)

        # Narrow column: the five highest powers and the status text, so the 3D view keeps the room.
        side_holder = QWidget()
        side_holder.setObjectName("page")
        side = QVBoxLayout(side_holder)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(10)
        bars_card = Card("Power by position", "slate")
        bars_column = QVBoxLayout(bars_card)
        bars_column.setContentsMargins(0, 0, 0, 0)
        self.bars = BarChart(top=5)
        self.bars.setFixedHeight(190)
        bars_column.addWidget(self.bars)
        side.addWidget(bars_card)
        self.info_label = muted(QLabel(""))
        self.info_label.setWordWrap(True)
        side.addWidget(self.info_label)
        hint = muted(QLabel("Click on the scalp map to move the transducer."))
        hint.setWordWrap(True)
        side.addWidget(hint)
        side.addStretch(1)
        side_holder.setFixedWidth(340)
        right.addWidget(side_holder)

        self.message = problem(QLabel(""))
        self.message.setWordWrap(True)
        root.addWidget(self.message)

    def set_enabled_results(self, on):
        """Enable the controls that need results (all except the folder button)."""
        for widget in (self.nucleus_box, self.save_button, self.best_button, self.localite_button,
                       self.brainsight_button, self.stop_button, self.head_check, self.beam_check, self.left_check,
                       self.right_check, self.all_left, self.all_right, *self.nuc_checks, *self.view_buttons):
            widget.setEnabled(on)

    def say(self, text):
        """Show a status message (red, like update_message)."""
        self.message.setText(text)
        self.log("MBN: " + text)

    # =========================================================================
    # 2. Events
    # =========================================================================

    def select_folder(self):
        """Choose and load a pre-calculation folder."""
        folder = QFileDialog.getExistingDirectory(self, "Select subject folder (not individual files)", "")
        if folder:
            self.load_folder(folder)

    def load_folder(self, folder):
        """Load the four result files of `folder`; returns True on success."""
        missing = results.missing_files(folder)
        if missing:
            self.say("Missing in " + str(folder) + ": " + ", ".join(missing))
            return False
        self.say(f"Loading pre-calculation results in {folder}, please wait...")
        self.repaint()
        try:
            if self.res is not None:
                self.res.close()
            self.res = results.Results(folder)
        except Exception as error:  # unreadable file: report, keep the previous state
            self.res = None
            self.say(f"Could not read {folder}: {error}")
            self.set_enabled_results(False)
            self.loaded.emit(None)
            return False
        self.nucleus_box.blockSignals(True)
        self.nucleus_box.clear()
        self.nucleus_box.addItems([name.replace("_", " ") for name in self.res.labels])
        self.nucleus_box.setCurrentIndex(0)
        self.nucleus_box.blockSignals(False)
        self.nucleus = 0
        for box, name in zip(self.nuc_checks, self.res.labels):
            box.setToolTip(name.replace("_", " "))
        self.set_enabled_results(True)
        self.say("Done!")
        self.loaded.emit(self.res)
        self.display_results()
        return True

    def nucleus_changed(self, index):
        """Show the scene for the newly selected target."""
        self.nucleus = max(index, 0)
        self.display_results()

    def display_results(self):
        """Build the whole scene for the selected nucleus and show the best position."""
        res = self.res
        if res is None:
            return
        self.stop_stream()
        n = min(self.nucleus, res.maps_faces.shape[1] - 1)
        self.nucleus = n
        faces1, faces2, loops1, loops2, loops_all = res.split_hemispheres()

        self.nuc_meshes = []
        for k, (v, f) in enumerate(res.nuclei):
            self.nuc_meshes.append(Mesh(v, f, np.array(CYAN if k == n else GRAY), alpha=0.3, visible=False, shaded=False))

        values = res.maps_verts[:, n]
        top = 0.95 * float(np.nanmax(values)) or 1.0
        colors = parula(np.nan_to_num(values) / top)
        self.scalp = [Mesh(res.us_vertices, faces1, colors, pickable=True),
                      Mesh(res.us_vertices, faces2, colors, pickable=True)]

        def loop_lines(vertices, loops):
            """Segments of all perimeter loops."""
            segs = [np.stack([vertices[l[:, 0]], vertices[l[:, 1]]], axis=1) for l in loops]
            return np.concatenate(segs) if segs else np.zeros((0, 2, 3))

        self.perimeters = [Lines(loop_lines(res.us_vertices, loops1), (0, 0, 0), 1.5, visible=False),
                           Lines(loop_lines(res.us_vertices, loops2), (0, 0, 0), 1.5, visible=False),
                           Lines(loop_lines(res.us_vertices, loops_all), (0, 0, 0), 1.5, visible=True)]
        sv, sf = res.skin
        self.head_lines = Lines(np.stack([sv[unique_edges(sf)[:, 0]], sv[unique_edges(sf)[:, 1]]], axis=1),
                                (0.4, 0.4, 0.4), 1.0, visible=False)

        self.plot_nuc[:] = False
        self.plot_nuc[n] = True
        self.sync_checkboxes()
        self.left_check.setChecked(True)
        self.right_check.setChecked(True)
        self.head_check.setChecked(False)
        self.beam_check.setChecked(True)
        self.transd_pos = self.best_pos = res.best_position(n)
        self.rebuild_dynamic()
        self.scene.camera.az, self.scene.camera.el = 30, 0
        self.scene.set_items(self.items(), fit=False)
        self.scene.fit(res.us_vertices)
        self.update_scalpmap_vis()
        self.update_nuclei_vis()
        self.say("Done!")

    def items(self):
        """All scene items in drawing order."""
        out = [*self.scalp, *self.perimeters, self.head_lines, *self.transd_items, *self.nuc_meshes, *self.beam_meshes]
        return [item for item in out if item is not None]

    def rebuild_dynamic(self):
        """Transducer and beam for the current position, plus the power bars."""
        res, pos, n = self.res, self.transd_pos, self.nucleus
        centre = res.center_mv[pos]
        nor = res.nor[pos]
        u1 = np.cross(nor, [1.0, 0, 0])
        u2 = np.cross(u1, nor)
        u1, u2 = u1 / np.linalg.norm(u1), u2 / np.linalg.norm(u2)
        theta = np.linspace(0, 2 * np.pi, 100)
        radius = res.transd_params[1] / 2000.0
        circle = centre + radius * np.cos(theta)[:, None] * u1 + radius * np.sin(theta)[:, None] * u2
        self.transd_items = [
            Lines(np.stack([circle[:-1], circle[1:]], axis=1), (0, 0, 0), 3.0),
            Points(centre[None, :], (0, 0, 0), 7.0),
            Lines(dashed(centre, centre - nor * 0.15), (0, 0, 0), 1.0),
        ]
        self.beam_meshes = []
        for (v, f), value in zip(res.beams.get(pos), res.beams.values):
            color = np.array([np.interp(value, np.linspace(0, 1, 64), self.beam_cmap[:, c]) for c in range(3)])
            self.beam_meshes.append(Mesh(v, f, color, alpha=float(value), visible=self.beam_check.isChecked(),
                                         shaded=False))
        labels = [name.replace("_", " ") for name in res.labels]
        self.bars.set_data(res.maps_faces[pos, :], labels, n)

    def refresh_position(self):
        """Redraw transducer, beam and bars after the position changed."""
        self.rebuild_dynamic()
        self.scene.set_items(self.items())

    def on_pick(self, item, face, point):
        """Click on a scalp-map face: move the transducer to the nearest position."""
        if self.res is None:
            return
        self.transd_pos = int(np.argmin(np.sum((self.res.center - point) ** 2, axis=1)))
        self.refresh_position()
        mm = point * 1000
        self.say(f"Current scalp map point = [ {mm[0]:3.1f}  {mm[1]:3.1f}  {mm[2]:3.1f} ], "
                 f"transducer position #{self.transd_pos + 1}")

    def go_to_best(self):
        """Jump to the best position of the current nucleus."""
        if self.res is None:
            return
        self.transd_pos = self.best_pos
        self.refresh_position()
        self.say(f"Best transducer position #{self.transd_pos + 1}")

    # --- visibility ----------------------------------------------------------------------------------------

    def sync_checkboxes(self):
        """Tick the nucleus boxes from `plot_nuc` and colour the current one."""
        for k, box in enumerate(self.nuc_checks):
            box.blockSignals(True)
            box.setChecked(bool(self.plot_nuc[k]))
            box.blockSignals(False)
            box.setStyleSheet(f"color: {TEAL}; font-weight: 600;" if k == self.nucleus else "")

    def update_nuclei_vis(self):
        """Show the ticked nuclei."""
        for k, mesh in enumerate(self.nuc_meshes):
            mesh.visible = bool(self.plot_nuc[k])
        self.scene.invalidate()

    def nucleus_toggled(self, index, state):
        """One nucleus checkbox changed."""
        self.plot_nuc[index] = state
        self.update_nuclei_vis()

    def select_side(self, side, state):
        """Toggle all left (0) or right (1) nuclei."""
        self.plot_nuc[side * 8:(side + 1) * 8] = state
        self.sync_checkboxes()
        self.update_nuclei_vis()

    def update_head_vis(self, state=None):
        """Head mesh checkbox."""
        if self.head_lines is not None:
            self.head_lines.visible = self.head_check.isChecked()
            self.scene.invalidate()

    def update_beam_vis(self, state=None):
        """Beam checkbox."""
        for mesh in self.beam_meshes:
            mesh.visible = self.beam_check.isChecked()
        self.scene.invalidate()

    def update_scalpmap_vis(self, state=None):
        """Show the left, right or both scalp-map halves and the matching perimeter."""
        if not self.scalp:
            return
        left, right = self.left_check.isChecked(), self.right_check.isChecked()
        self.scalp[0].visible, self.scalp[1].visible = left, right
        self.perimeters[0].visible = left and not right
        self.perimeters[1].visible = right and not left
        self.perimeters[2].visible = left and right
        self.scene.invalidate()

    # --- streaming ----------------------------------------------------------------------------------------

    def start_localite(self):
        """Ask for the Localite address and start following the coil."""
        if self.res is None:
            return
        host, ok = QInputDialog.getText(self, "Localite", "Enter IP address of Localite system:")
        if not ok:
            return
        port, ok = QInputDialog.getText(self, "Localite", "Enter transmitting JSON port #:")
        if not ok:
            return
        self.say(f"Attempting to open TCP/IP connection to {host}:{port}, please wait...")
        self.repaint()
        try:
            c_ras = self.res.c_ras
            if c_ras is None:
                self.say("No localite_offset.mat in the folder: coordinates are used as they come (offset 0).")
            self.stream = streaming.LocaliteConnection(host, int(port), c_ras)
        except (OSError, ValueError) as error:
            self.say(f"Could not open TCPIP {host}:{port} - {error}")
            return
        self.begin_stream("Streaming Localite coordinates")

    def start_brainsight(self):
        """Pick the Brainsight streaming file and start following it."""
        if self.res is None:
            return
        self.say("Please select Brainsight streaming text file")
        name, _ = QFileDialog.getOpenFileName(self, "Select Brainsight streaming file", "", "Text files (*.txt)")
        if not name:
            return
        self.stream = streaming.BrainsightTail(name)
        self.begin_stream("Streaming Brainsight coordinates")

    def begin_stream(self, name):
        """Start the polling timer."""
        self.stream_name = name
        self.stream_pos = -1
        self.say(name)
        self.timer.start()

    def stop_stream(self):
        """Stop following the camera."""
        self.timer.stop()
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def poll_stream(self):
        """Move the transducer to the position nearest to the latest tracked point."""
        if self.stream is None:
            return
        try:
            point = self.stream.poll()
        except (OSError, ConnectionError) as error:
            self.stop_stream()
            self.say(f"Streaming stopped: {error}")
            return
        if point is None:
            return
        distances = np.linalg.norm(self.res.center - point, axis=1)
        pos = int(np.argmin(distances))
        if pos != self.stream_pos:
            self.stream_pos = pos
            self.transd_pos = pos
            mm = point * 1000
            self.say(f"{self.stream_name}: Current scalp map point = [ {mm[0]:3.1f}  {mm[1]:3.1f}  {mm[2]:3.1f} ], "
                     f"TD pos. #{pos + 1}, D={distances[pos] * 1000:3.1f} mm")
            self.refresh_position()

    # --- figures ------------------------------------------------------------------------------------------

    def save_figures(self):
        """Save the 3D view and the power bars as PNG files in the result folder."""
        if self.res is None or not self.scalp:
            self.say("Nothing to save yet: display results first.")
            return
        base = self.res.folder / f"FIG_{self.res.labels[self.nucleus].replace('_', '')}_transd{self.transd_pos + 1}"
        self.say(f"Saving figures to {base}_*.png...")
        self.scene.grab_image().save(str(base) + "_beam.png")
        self.bars.grab().save(str(base) + "_power.png")
        self.say(f"Saving figures to {base}_*.png... Done!")

    def shutdown(self):
        """Stop streaming and release the files."""
        self.stop_stream()
        if self.res is not None:
            self.res.close()
