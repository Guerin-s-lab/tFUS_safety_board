"""MBN data preparation tab: raw MRI to the three MBN inputs, with every processing stage visible.

Structure of this file:
1. `SliceViewer` — three orthogonal views (axial, coronal, sagittal) of one volume with an optional overlay.
2. `PrepPanel` — source and options, the list of stages with their status, the figures of the selected stage,
   the log, and the hand-over to the pre-calculation tab.
"""

import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMenu, QPlainTextEdit, QProgressBar, QPushButton, QRadioButton, QSizePolicy, QSlider, QSpinBox,
    QVBoxLayout, QWidget)
from scipy import ndimage as ndi

import safety
from mbn_core import ATLAS_INDICES, imaging, prep
from mbn_precalc_view import Job
from mbn_style import Card, fit_width, ghost, muted, problem, scrolled

DEFAULT_ROOT = safety.ROOT / "mbn_data"
STATUS_COLOURS = {"pending": "#b0b0b0", "running": "#e69500", "done": "#16a34a", "error": "#c00000", "cached": "#2563eb"}
LABEL_TABLE = prep.label_lookup()
TARGET_MASK = np.zeros(LABEL_TABLE.shape[0], bool)
TARGET_MASK[ATLAS_INDICES] = True


# =============================================================================
# 1. Slice viewer
# =============================================================================

class Layer:
    """One thing to show: a base volume, an optional overlay and the voxel size (mm) along the three axes."""

    def __init__(self, base=None, overlay=None, kind="none", voxel=(1.0, 1.0, 1.0), title=""):
        """`kind`: labels (integer segmentation), mask (boolean, outlined), weight (0..1 red intensity)."""
        self.base = base
        self.overlay = overlay
        self.kind = kind
        self.voxel = voxel
        self.title = title
        self.depth = None  # callable returning the distance (mm) of each voxel to the head surface
        reference = base if base is not None else overlay
        self.shape = tuple(reference.shape[:3]) if reference is not None else (1, 1, 1)
        self.low, self.high = 0.0, 1.0
        if base is not None:
            sample = base[::3, ::3, ::3]
            positive = sample[sample > sample.min()]
            self.low = float(sample.min())
            self.high = float(np.percentile(positive, 99.5)) if positive.size else self.low + 1.0


def take(volume, axis, index):
    """Display slice of an LIA volume: 0 axial, 1 coronal, 2 sagittal (anterior at the top or left, patient's
    left on the right of the screen)."""
    if axis == 0:
        return volume[:, index, ::-1].T
    if axis == 1:
        return volume[:, :, index].T
    return volume[index, :, ::-1]


class SlicePane(QWidget):
    """One orthogonal plane with its crosshair."""

    clicked = Signal(int, float, float)  # axis, column fraction, row fraction
    scrolled = Signal(int, int)  # axis, step

    def __init__(self, axis, name):
        """Empty pane."""
        super().__init__()
        self.axis, self.name = axis, name
        self.image = None
        self.cross = (0.5, 0.5)
        self.aspect = 1.0
        self.setMinimumSize(160, 160)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def target_rect(self):
        """Where the image is drawn (aspect preserved, centred)."""
        width, height = self.width(), self.height() - 16
        if self.image is None:
            return QRectF(0, 16, width, height)
        scale = min(width / self.aspect, height)
        w, h = scale * self.aspect, scale
        return QRectF((width - w) / 2, 16 + (height - h) / 2, w, h)

    def paintEvent(self, _event):
        """Image, crosshair and plane name."""
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(20, 20, 20))
        painter.setPen(QColor(200, 200, 200))
        painter.drawText(6, 12, self.name)
        if self.image is not None:
            rect = self.target_rect()
            painter.drawImage(rect, self.image)
            painter.setPen(QPen(QColor(255, 220, 0, 170), 1))
            x = rect.left() + self.cross[0] * rect.width()
            y = rect.top() + self.cross[1] * rect.height()
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))

    def mousePressEvent(self, event):
        """Move the crosshair."""
        if self.image is None:
            return
        rect = self.target_rect()
        fx = (event.position().x() - rect.left()) / rect.width()
        fy = (event.position().y() - rect.top()) / rect.height()
        if 0 <= fx <= 1 and 0 <= fy <= 1:
            self.clicked.emit(self.axis, fx, fy)

    mouseMoveEvent = mousePressEvent

    def wheelEvent(self, event):
        """Scroll through the slices."""
        self.scrolled.emit(self.axis, 1 if event.angleDelta().y() > 0 else -1)


class SliceViewer(QWidget):
    """Axial, coronal and sagittal panes sharing one crosshair, with overlay controls."""

    def __init__(self):
        """Three panes, sliders, overlay opacity."""
        super().__init__()
        self.layer = Layer()
        self.position = [128, 128, 128]
        self.panes = [SlicePane(0, "Axial"), SlicePane(1, "Coronal"), SlicePane(2, "Sagittal")]
        self.sliders = []
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        for column, pane in enumerate(self.panes):
            pane.clicked.connect(self.pick)
            pane.scrolled.connect(self.scroll)
            slider = QSlider(Qt.Horizontal)
            slider.valueChanged.connect(lambda value, axis=pane.axis: self.set_slice(axis, value))
            self.sliders.append(slider)
            grid.addWidget(pane, 0, column)
            grid.addWidget(slider, 1, column)
        controls = QHBoxLayout()
        self.title = QLabel("")
        self.show_overlay = QCheckBox("Overlay")
        self.show_overlay.setChecked(True)
        self.show_overlay.toggled.connect(self.redraw)
        self.opacity = QSlider(Qt.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(45)
        self.opacity.setFixedWidth(120)
        self.opacity.valueChanged.connect(self.redraw)
        self.coordinates = QLabel("")
        self.peel = QDoubleSpinBox()
        self.peel.setRange(0, 60)
        self.peel.setDecimals(0)
        self.peel.setSuffix(" mm")
        self.peel.setToolTip("Hide the outer layer of the head (scalp, skull) to see the brain")
        self.peel.valueChanged.connect(self.redraw)
        controls.addWidget(self.title, 1)
        controls.addWidget(self.coordinates)
        controls.addWidget(QLabel("Peel"))
        controls.addWidget(self.peel)
        controls.addWidget(self.show_overlay)
        controls.addWidget(QLabel("opacity"))
        controls.addWidget(self.opacity)
        grid.addLayout(controls, 2, 0, 1, 3)

    def set_layer(self, layer):
        """Show a new layer, keeping the crosshair where it is when the grid allows."""
        self.layer = layer
        self.title.setText(layer.title)
        self.peel.setEnabled(layer.depth is not None)
        for slider, size in zip(self.sliders, (layer.shape[1], layer.shape[2], layer.shape[0])):
            slider.blockSignals(True)
            slider.setRange(0, max(size - 1, 0))
            slider.blockSignals(False)
        self.position = [min(max(p, 0), n - 1) for p, n in zip(self.position, layer.shape)]
        if layer.base is None and layer.overlay is None:
            for pane in self.panes:
                pane.image = None
                pane.update()
            return
        self.redraw()

    def pick(self, axis, fx, fy):
        """Crosshair moved by a click in plane `axis`."""
        ni, nj, nk = self.layer.shape
        if axis == 0:  # columns i, rows k reversed
            self.position[0] = int(np.clip(fx * ni, 0, ni - 1))
            self.position[2] = int(np.clip((1 - fy) * nk, 0, nk - 1))
        elif axis == 1:  # columns i, rows j
            self.position[0] = int(np.clip(fx * ni, 0, ni - 1))
            self.position[1] = int(np.clip(fy * nj, 0, nj - 1))
        else:  # columns k reversed, rows j
            self.position[2] = int(np.clip((1 - fx) * nk, 0, nk - 1))
            self.position[1] = int(np.clip(fy * nj, 0, nj - 1))
        self.redraw()

    def scroll(self, axis, step):
        """Wheel in plane `axis`."""
        index = {0: 1, 1: 2, 2: 0}[axis]
        self.position[index] = int(np.clip(self.position[index] + step, 0, self.layer.shape[index] - 1))
        self.redraw()

    def set_slice(self, axis, value):
        """Slider of plane `axis`."""
        self.position[{0: 1, 1: 2, 2: 0}[axis]] = value
        self.redraw()

    def compose(self, axis):
        """RGB image of one plane."""
        layer = self.layer
        index = self.position[{0: 1, 1: 2, 2: 0}[axis]]
        if layer.base is not None:
            gray = take(layer.base, axis, index).astype(np.float32)
            gray = np.clip((gray - layer.low) / max(layer.high - layer.low, 1e-6), 0, 1) * 255
            rgb = np.repeat(gray[:, :, None], 3, axis=2)
        else:
            rgb = np.zeros(take(layer.overlay, axis, index).shape + (3,), np.float32)
        if layer.overlay is not None and self.show_overlay.isChecked():
            alpha = self.opacity.value() / 100.0
            data = take(layer.overlay, axis, index)
            if layer.kind == "labels":
                labels = np.clip(data.astype(np.int64), 0, LABEL_TABLE.shape[0] - 1)
                colour = LABEL_TABLE[labels].astype(np.float32)
                weight = (labels > 0)[:, :, None] * alpha
                rgb = rgb * (1 - weight) + colour * weight
            elif layer.kind == "targets":
                labels = np.clip(data.astype(np.int64), 0, LABEL_TABLE.shape[0] - 1)
                colour = LABEL_TABLE[labels].astype(np.float32)
                weight = TARGET_MASK[labels][:, :, None] * max(alpha, 0.6)
                rgb = rgb * (1 - weight) + colour * weight
            elif layer.kind == "weight":
                weight = np.clip(data.astype(np.float32), 0, 1)[:, :, None] * alpha * 1.6
                rgb = rgb * (1 - np.clip(weight, 0, 1)) + np.array([255, 40, 40], np.float32) * np.clip(weight, 0, 1)
            elif layer.kind == "mask":
                mask = data > 0
                edge = mask & ~ndi.binary_erosion(mask, iterations=1)
                fill = mask[:, :, None] * alpha * 0.35
                rgb = rgb * (1 - fill) + np.array([60, 220, 255], np.float32) * fill
                rgb[edge] = (60, 220, 255)
        if self.peel.value() > 0 and layer.depth is not None:
            rgb[take(layer.depth(), axis, index) <= self.peel.value()] = 0
        return np.ascontiguousarray(rgb.astype(np.uint8))

    def redraw(self, *_):
        """Refresh the three planes."""
        layer = self.layer
        if layer.base is None and layer.overlay is None:
            return
        vi, vj, vk = layer.voxel
        ni, nj, nk = layer.shape
        for pane in self.panes:
            rgb = self.compose(pane.axis)
            height, width = rgb.shape[:2]
            pane.image = QImage(rgb.data, width, height, 3 * width, QImage.Format_RGB888).copy()
            pane.aspect = {0: (ni * vi) / (nk * vk), 1: (ni * vi) / (nj * vj), 2: (nk * vk) / (nj * vj)}[pane.axis]
            i, j, k = self.position
            pane.cross = {0: (i / ni + 0.5 / ni, 1 - (k / nk + 0.5 / nk)), 1: (i / ni + 0.5 / ni, j / nj + 0.5 / nj),
                          2: (1 - (k / nk + 0.5 / nk), j / nj + 0.5 / nj)}[pane.axis]
            pane.update()
        for slider, value in zip(self.sliders, (self.position[1], self.position[2], self.position[0])):
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)
        i, j, k = self.position
        text = f"voxel ({i}, {j}, {k})"
        for volume in (layer.base, layer.overlay):
            if volume is not None:
                text += f"   {float(volume[i, j, k]):.4g}"
                break
        if layer.kind in ("labels", "targets") and layer.overlay is not None:
            text += f"   label {int(layer.overlay[i, j, k])}"
        self.coordinates.setText(text)


# =============================================================================
# 2. Panel
# =============================================================================

STAGE_HELP = {
    "load": "Reads the raw T1 (NIfTI file or DICOM folder) and checks the voxel size and field of view.",
    "conform": "Resamples to 256³ voxels of 1 mm in LIA orientation: the grid SAMSEG and MBN work on. "
               "Also fixes the volume centre used to convert Localite coordinates.",
    "segment": "SAMSEG labels the brain structures, the skull and the scalp. About 10 minutes, once per subject.",
    "porosity": "Bone porosity: 1 in soft tissue, lower inside the skull. Used to attenuate and delay the beam.",
    "hmask": "Everything labelled by SAMSEG, closed and smoothed. The scalp mesh is generated from it.",
    "export": "Reslices the volumes for the MBN viewers and writes the .mat inputs next to the volume centre.",
}


class PrepPanel(QWidget):
    """From a raw MRI to the MBN inputs, with a view of every stage."""

    ready = Signal(object)  # dict(hmask, poro, aseg, c_ras) resliced, for the pre-calculation tab
    stage_changed = Signal(str, str)

    def __init__(self, log_callback=None):
        """Build the panel and the empty state."""
        super().__init__()
        self.setObjectName("page")
        self.log = log_callback or (lambda text: None)
        self.prep = None
        self.job = None
        self.source = ""
        self.existing_seg = self.existing_poro = ""
        self.current = None
        self.started = 0.0
        self.status = {stage: "pending" for stage in prep.STAGES}
        self.layers = {}
        self._build_ui()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.stage_changed.connect(self.on_stage)

    # --- layout ------------------------------------------------------------------

    def _build_ui(self):
        """Left: source, options, stages; right: viewer and log."""
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)
        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 8, 0)
        left.setSpacing(6)
        holder = QWidget()
        holder.setObjectName("page")
        holder.setLayout(left)
        scroll = scrolled(holder)
        root.addWidget(scroll)

        source = Card("1  Raw MRI", "indigo")
        grid = QGridLayout(source)
        grid.setSpacing(4)
        self.source_label = muted(QLabel("No file chosen"))
        self.source_label.setWordWrap(True)
        self.source_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        grid.addWidget(self.source_label, 0, 0, 1, 2)
        buttons_row = QHBoxLayout()
        new_button = ghost(QPushButton("New from raw MRI"))
        new_menu = QMenu(new_button)
        new_menu.addAction("NIfTI file…", self.browse_file)
        new_menu.addAction("DICOM folder…", self.browse_dicom)
        new_menu.addSeparator()
        new_menu.addAction("Change work folder…", self.browse_folder)
        new_button.setMenu(new_menu)
        buttons_row.addWidget(new_button)
        buttons_row.addWidget(ghost(QPushButton("Open a subject…", clicked=self.open_subject)))
        grid.addLayout(buttons_row, 1, 0, 1, 2)
        grid.addWidget(QLabel("Subject"), 2, 0)
        self.name_edit = QLineEdit("subject")
        grid.addWidget(self.name_edit, 2, 1)
        self.folder_edit = QLineEdit(str(DEFAULT_ROOT))
        self.folder_edit.setToolTip("Work folder: each subject gets its own sub-folder here")
        self.folder_edit.setVisible(False)
        left.addWidget(source)

        options = Card("2  Options", "teal")
        grid = QGridLayout(options)
        grid.setSpacing(4)
        self.seg_choice = QComboBox()
        self.seg_choice.addItems(["SAMSEG (WSL)", "Existing seg.nii", "In subject folder"])
        self.seg_choice.model().item(2).setEnabled(False)
        self.seg_button = ghost(QPushButton("Browse…", clicked=self.browse_seg))
        self.seg_button.setEnabled(False)
        self.seg_choice.currentIndexChanged.connect(lambda index: self.seg_button.setEnabled(index == 1))
        grid.addWidget(QLabel("Segmentation"), 0, 0)
        grid.addWidget(self.seg_choice, 0, 1)
        grid.addWidget(self.seg_button, 0, 2)
        self.poro_choice = QComboBox()
        self.poro_choice.addItems(["Uniform bone", "Existing poro.nii (pCT)", "In subject folder"])
        self.poro_choice.model().item(2).setEnabled(False)
        self.poro_button = ghost(QPushButton("Browse…", clicked=self.browse_poro))
        self.poro_button.setEnabled(False)
        self.poro_choice.currentIndexChanged.connect(lambda index: self.poro_button.setEnabled(index == 1))
        grid.addWidget(QLabel("Porosity"), 1, 0)
        grid.addWidget(self.poro_choice, 1, 1)
        grid.addWidget(self.poro_button, 1, 2)
        grid.addWidget(QLabel("Threads"), 2, 0)
        self.threads = QSpinBox()
        self.threads.setRange(1, 64)
        self.threads.setValue(8)
        grid.addWidget(self.threads, 2, 1)
        self.redo_check = QCheckBox("Recompute all")
        self.redo_check.setToolTip("Ignore the stages already computed in the subject folder")
        grid.addWidget(self.redo_check, 2, 2)
        left.addWidget(options)

        stages = Card("3  Processing", "blue")
        column = QVBoxLayout(stages)
        self.stage_list = QListWidget()
        self.stage_list.setFixedHeight(6 * 22 + 10)
        for stage in prep.STAGES:
            item = QListWidgetItem()
            item.setData(Qt.UserRole, stage)
            item.setSizeHint(QSize(0, 22))
            self.stage_list.addItem(item)
        self.stage_list.currentRowChanged.connect(self.select_stage)
        column.addWidget(self.stage_list)
        buttons = QHBoxLayout()
        self.run_button = QPushButton("Run all", clicked=self.run_all)
        self.stage_button = ghost(QPushButton("Run this stage", clicked=self.run_selected))
        self.cancel_button = QPushButton("Cancel", clicked=self.cancel)
        self.cancel_button.setProperty("role", "danger")
        self.cancel_button.setEnabled(False)
        buttons.addWidget(self.run_button, 2)
        buttons.addWidget(self.stage_button, 2)
        buttons.addWidget(self.cancel_button, 1)
        column.addLayout(buttons)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setFixedHeight(8)
        self.progress.setTextVisible(False)
        column.addWidget(self.progress)
        left.addWidget(stages)

        report_card = Card("Stage details", "slate")
        report_column = QVBoxLayout(report_card)
        self.report_label = QLabel("")
        self.report_label.setWordWrap(True)
        self.report_label.setTextFormat(Qt.RichText)
        self.report_label.setAlignment(Qt.AlignTop)
        report_column.addWidget(self.report_label)
        left.addStretch(1)
        self.send_button = QPushButton("Send to the pre-calculation  ▶", clicked=self.send)
        self.send_button.setProperty("role", "go")
        self.send_button.setEnabled(False)
        left.addWidget(self.send_button)
        fit_width(scroll, 340)

        right = QVBoxLayout()
        right.setSpacing(10)
        view_card = Card("Image", "slate")
        view_column = QVBoxLayout(view_card)
        view_column.setContentsMargins(0, 0, 0, 0)
        self.viewer = SliceViewer()
        view_column.addWidget(self.viewer)
        right.addWidget(view_card, 1)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(500)
        self.log_view.setFixedHeight(150)
        bottom = QHBoxLayout()
        bottom.setSpacing(10)
        bottom.addWidget(report_card, 3)
        bottom.addWidget(self.log_view, 2)
        right.addLayout(bottom)
        root.addLayout(right, 1)
        self.refresh_list()

    # --- source ---------------------------------------------------------------------

    def set_source(self, path):
        """Remember the raw MRI and suggest the subject name."""
        self.source = str(path)
        self.source_label.setText(Path(self.source).name)
        self.source_label.setToolTip(self.source)
        stem = Path(path).name
        for suffix in (".nii.gz", ".nii"):
            if stem.lower().endswith(suffix):
                stem = stem[:-len(suffix)]
        self.name_edit.setText(stem.replace(" ", "_") or "subject")

    def browse_folder(self):
        """Choose the work folder (each subject gets a sub-folder)."""
        path = QFileDialog.getExistingDirectory(self, "Work folder", self.folder_edit.text())
        if path:
            self.folder_edit.setText(path)

    def browse_file(self):
        """Choose a NIfTI file."""
        path, _ = QFileDialog.getOpenFileName(self, "Raw T1 MRI", "", "NIfTI (*.nii *.nii.gz)")
        if path:
            self.set_source(path)
            self.load_raw_preview()

    def browse_dicom(self):
        """Choose a DICOM folder."""
        path = QFileDialog.getExistingDirectory(self, "DICOM series folder")
        if path:
            self.set_source(path)
            self.load_raw_preview()

    def browse_seg(self):
        """Choose an existing segmentation."""
        path, _ = QFileDialog.getOpenFileName(self, "seg.nii (SAMSEG on the conformed T1)", "", "NIfTI (*.nii *.nii.gz)")
        if path:
            self.existing_seg = path
            self.seg_button.setText(Path(path).name)

    def browse_poro(self):
        """Choose an existing porosity."""
        path, _ = QFileDialog.getOpenFileName(self, "poro.nii", "", "NIfTI (*.nii *.nii.gz)")
        if path:
            self.existing_poro = path
            self.poro_button.setText(Path(path).name)

    def subject_folder(self):
        """Work folder of this subject."""
        return Path(self.folder_edit.text().strip() or str(DEFAULT_ROOT)) / (self.name_edit.text().strip() or "subject")

    def open_subject(self):
        """Load the stages already computed in a subject folder, to look at them or to continue."""
        path = QFileDialog.getExistingDirectory(self, "Subject folder (contains T1.nii, seg.nii…)", str(DEFAULT_ROOT))
        if not path:
            return
        folder = Path(path)
        self.folder_edit.setText(str(folder.parent))
        self.name_edit.setText(folder.name)
        self.prep = prep.load_cached(prep.Prep(folder, log=self.say))
        for stage, key in (("conform", "t1"), ("segment", "seg"), ("porosity", "poro"), ("hmask", "hmask")):
            self.status[stage] = "cached" if getattr(self.prep, key) is not None else "pending"
        if self.prep.path("hmask").is_file() and (folder / prep.INPUTS / "hmask_resliced.mat").is_file():
            self.status["export"] = "cached"
        self.refresh_list()
        self.rebuild_layers()
        self.stage_list.setCurrentRow(2 if self.prep.seg is not None else 1)
        self.send_button.setEnabled(self.can_send())
        notes = []
        for combo, have, name in ((self.seg_choice, self.prep.seg is not None, "segmentation"),
                                  (self.poro_choice, self.prep.poro is not None, "porosity")):
            combo.model().item(2).setEnabled(have)
            combo.setCurrentIndex(2 if have else 0)
            notes.append(f"{name} " + ("found" if have else "missing"))
        self.source_label.setToolTip(str(folder))
        self.source_label.setText(f"{folder.name}: " + ", ".join(notes) + (
            ". Run all will only compute what is missing." if not all(
                x is not None for x in (self.prep.seg, self.prep.poro)) else ". Nothing to recompute."))
        self.say(f"Opened {folder}: " + ", ".join(notes))

    def load_raw_preview(self):
        """Read the raw MRI right away so it can be inspected before anything runs."""
        try:
            self.prep = prep.Prep(self.subject_folder(), log=self.say)
            report = self.prep.load(self.source)
        except Exception as error:
            self.report_label.setText(f"<span style='color:#c00000'>{error}</span>")
            return
        self.status["load"] = "done"
        self.reports_changed()
        self.rebuild_layers()
        self.refresh_list()
        self.stage_list.setCurrentRow(0)
        self.say("Raw MRI loaded: " + str(report["size"]))

    # --- stages -----------------------------------------------------------------------

    def say(self, text):
        """Append to the log."""
        self.log_view.appendPlainText(text)
        self.log("MBN prep: " + text)

    def refresh_list(self):
        """Redraw the stage rows (colour dot, title, time)."""
        for row, stage in enumerate(prep.STAGES):
            item = self.stage_list.item(row)
            state = self.status[stage]
            seconds = self.prep.times.get(stage) if self.prep is not None else None
            tail = ""
            if state == "running":
                tail = f"   {int(time.time() - self.started)} s"
            elif seconds is not None:
                tail = f"   {seconds:.0f} s"
            elif state == "cached":
                tail = "   (kept)"
            item.setText(f"●  {prep.STAGE_TITLES[stage]}{tail}")
            item.setForeground(QColor(STATUS_COLOURS[state]))

    def tick(self):
        """Elapsed time of the running stage."""
        self.refresh_list()

    def on_stage(self, stage, state):
        """A stage started or finished (called in the GUI thread)."""
        self.status[stage] = state
        if state == "running":
            self.current = stage
            self.started = time.time()
        else:
            self.rebuild_layers()
            self.reports_changed()
            self.stage_list.setCurrentRow(prep.STAGES.index(stage))
        self.refresh_list()

    def can_send(self):
        """True when the three volumes exist."""
        return self.prep is not None and all(v is not None for v in (self.prep.seg, self.prep.poro, self.prep.hmask))

    def rebuild_layers(self):
        """Layers shown for each stage, from what the pipeline holds."""
        p = self.prep
        self.layers = {}
        if p is None:
            return
        cache = {}

        def depth():
            """Distance to the head surface in mm (computed once, on first use)."""
            if "map" not in cache:
                QApplication.setOverrideCursor(Qt.WaitCursor)
                try:
                    inside = p.hmask if p.hmask is not None else (p.seg > 0)
                    cache["map"] = ndi.distance_transform_edt(inside).astype(np.float32)
                finally:
                    QApplication.restoreOverrideCursor()
            return cache["map"]
        if p.raw is not None:
            data, affine = imaging.reorient(p.raw, p.raw_affine, "LIA")
            self.layers["load"] = Layer(data, None, "none", tuple(np.linalg.norm(affine[:3, :3], axis=0)),
                                        "Raw MRI (reoriented for display, no resampling)")
        if p.t1 is not None:
            self.layers["conform"] = Layer(p.t1, None, "none", (1, 1, 1), "Conformed T1: 256³ × 1 mm, LIA")
        if p.seg is not None:
            self.layers["segment"] = Layer(p.t1, p.seg, "labels", (1, 1, 1), "SAMSEG segmentation on the T1")
        if p.poro is not None:
            self.layers["porosity"] = Layer(p.t1, 1.0 - p.poro, "weight", (1, 1, 1),
                                            "Bone: red where porosity is lower than 1")
        if p.hmask is not None:
            self.layers["hmask"] = Layer(p.t1, p.hmask, "mask", (1, 1, 1), "Head mask (blue outline)")
        if p.seg is not None:
            self.layers["export"] = Layer(p.t1, p.seg, "targets", (1, 1, 1), "The 16 target nuclei MBN will use")
        if p.seg is not None or p.hmask is not None:
            for name, layer in self.layers.items():
                if name != "load":
                    layer.depth = depth

    def select_stage(self, row):
        """Show the layer and the figures of the stage."""
        if row < 0:
            return
        stage = prep.STAGES[row]
        layer = self.layers.get(stage)
        self.viewer.set_layer(layer if layer is not None else Layer())
        self.reports_changed()

    def reports_changed(self):
        """Describe the selected stage."""
        row = self.stage_list.currentRow()
        if row < 0:
            return
        stage = prep.STAGES[row]
        html = f"<b>{prep.STAGE_TITLES[stage]}</b><br>{STAGE_HELP[stage]}"
        report = self.prep.reports.get(stage) if self.prep is not None else None
        if report:
            rows = []
            for key, value in report.items():
                if key == "warnings":
                    continue
                rows.append(f"{key.replace('_', ' ')}: {value}")
            html += "<br><br>" + "<br>".join(rows)
            for warning in report.get("warnings", []):
                html += f"<br><span style='color:#b45309'>⚠ {warning}</span>"
        self.report_label.setText(html)

    # --- running --------------------------------------------------------------------------

    def busy(self, running):
        """Enable the controls according to the job state."""
        self.run_button.setEnabled(not running)
        self.stage_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        if running:
            self.timer.start(1000)
        else:
            self.timer.stop()

    def run_all(self):
        """Run every stage."""
        self.run_stages(prep.STAGES)

    def run_selected(self):
        """Run the selected stage only (the earlier ones are read from the work folder)."""
        row = self.stage_list.currentRow()
        if row >= 0:
            stage = prep.STAGES[row]
            self.run_stages((stage,))

    def run_stages(self, stages):
        """Start a background job for `stages`."""
        if self.job is not None and self.job.isRunning():
            return
        use_existing_seg = self.existing_seg if self.seg_choice.currentIndex() == 1 else None
        use_existing_poro = self.existing_poro if self.poro_choice.currentIndex() == 1 else None
        if self.seg_choice.currentIndex() == 1 and not use_existing_seg:
            self.report_label.setText("<span style='color:#c00000'>Choose the seg.nii file first.</span>")
            return
        if "load" in stages and not self.source and not use_existing_seg:
            self.report_label.setText("<span style='color:#c00000'>Choose the raw MRI first (NIfTI file or DICOM "
                                      "folder).</span>")
            return
        folder = self.subject_folder()
        if self.prep is None or self.prep.folder != folder:
            self.prep = prep.load_cached(prep.Prep(folder, log=self.say))
        pipeline = self.prep
        redo = self.redo_check.isChecked()
        threads = self.threads.value()
        source = self.source if ("load" in stages or pipeline.raw is None) else None
        self.send_button.setEnabled(False)
        self.progress.setValue(0)
        self.busy(True)

        def work(job):
            """Pipeline in the worker thread."""
            pipeline.log = job.message.emit
            pipeline.cancel = job.cancelled.is_set
            pipeline.progress = job.progress.emit
            return pipeline.run(source=source, existing_seg=use_existing_seg, existing_poro=use_existing_poro, redo_poro=(self.poro_choice.currentIndex() == 0),
                                threads=threads, redo=redo or len(stages) == 1, stages=stages,
                                stage_callback=lambda s, st: self.stage_changed.emit(s, st))

        self.job = Job(work)
        self.job.message.connect(self.say)
        self.job.progress.connect(lambda done, total: self.progress.setValue(int(100 * done / max(total, 1))))
        self.job.done.connect(self.finished_ok)
        self.job.failed.connect(self.finished_error)
        self.job.start()

    def finished_ok(self, _reports):
        """Pipeline finished."""
        self.busy(False)
        self.send_button.setEnabled(self.can_send())
        self.say("Done." + (" The volumes can be sent to the pre-calculation." if self.can_send() else ""))

    def finished_error(self, text):
        """Pipeline failed or cancelled."""
        self.busy(False)
        if self.current is not None and self.status.get(self.current) == "running":
            self.status[self.current] = "error"
        self.refresh_list()
        self.report_label.setText(f"<span style='color:#c00000'>{text}</span>")
        self.say(text)
        self.send_button.setEnabled(self.can_send())

    def cancel(self):
        """Stop the running job."""
        if self.job is not None:
            self.job.cancelled.set()
            self.say("Cancelling…")

    # --- hand-over ----------------------------------------------------------------------------

    def send(self):
        """Give the resliced volumes to the pre-calculation tab."""
        p = self.prep
        if not self.can_send():
            return
        self.ready.emit({"hmask": prep.reslice(p.hmask).astype(float), "poro": prep.reslice(p.poro),
                         "aseg": prep.reslice(p.seg).astype(np.int32), "c_ras": p.c_ras,
                         "folder": str(p.folder)})

    def shutdown(self):
        """Stop background work."""
        self.timer.stop()
        if self.job is not None and self.job.isRunning():
            self.job.cancelled.set()
            self.job.wait(5000)
