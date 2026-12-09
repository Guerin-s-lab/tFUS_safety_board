"""Modular UI cards, waveform plots, and collapsible log dock for the main Console tab.

Structure of this file:
1. Shared UI and plot factory helpers.
2. `TransducerCard` — transducer selector with live `safety/transducers/` watcher.
3. `ExperimentCard` — linked fMRI block-design timing card (`TR`, `TR_on`, `TR_off`, `blocks`, `acq`).
4. `PulseBar` — linked single-pulse bar (`PRF`, `T_RF`, `T_gap`, `duty`, `Tukey`, `drive_v`).
5. `LimitsCard` — FDA MI / ISPPA / ISPTA gauges, derating toggle, and `Max` buttons.
6. `PulsePlotCard` and `ExperimentPlotCard` — planned envelope and block timeline plots.
7. `LogDock` — collapsible session log drawer and footer strip.
"""

import math
import os
from datetime import datetime

from PySide6.QtCore import QFileSystemWatcher, Qt, QTimer
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton,
    QSizePolicy, QVBoxLayout, QWidget,
)
import numpy as np
import pyqtgraph as pg

import safety
import signals
import timing
from widgets import (
    AMBER, COLORS, PARAMS, RED, Dimension, FlowLayout, Gauge, UnitBox, fmt, font, label, pair, repolish,
)

WHEEL_HINT = "\nMouse wheel or arrows: leading digit, with Ctrl: next digit. The unit follows the value; type 0 for zero."
SESSION_NAMES = {"tr_s": "TR", "on_tr": "TR on", "off_tr": "TR off", "blocks": "blocks", "acq_min": "acquisition"}
FORMULAS = {
    "mi": "MI = p / sqrt(f0)",
    "isppa": "ISPPA = p² / (2 rho c)",
    "ispta": "ISPTA = ISPPA x duty cycle",
}
DERATED_FORMULAS = {
    "mi": "MI = p.3 / sqrt(f0)",
    "isppa": "ISPPA.3 = p.3² / (2 rho c)",
    "ispta": "ISPTA.3 = ISPPA.3 x duty cycle",
}


def _read_label():
    """Right-aligned bold readout label used inside parameter cards."""
    widget = label("-", "read", True)
    widget.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    return widget


def _make_linked_spin(slot, key, value, low, high, box):
    """Configure a UnitBox whose edits notify `slot(key)` only after commit or wheel step."""
    box.setRange(low, high)
    box.setValue(value)
    box.setKeyboardTracking(False)
    box.valueChanged.connect(lambda _, name=key: slot(name))
    return box


def _style_card(frame, tone):
    """Apply the standard rounded card object name and accent tone property."""
    frame.setObjectName("card")
    frame.setProperty("tone", tone)


def _create_plot(tooltip):
    """Create a configured pyqtgraph PlotWidget with clean axes and zoom-only x interaction."""
    plot = pg.PlotWidget()
    plot.setMouseEnabled(x=True, y=False)
    plot.setMenuEnabled(False)
    plot.hideButtons()
    plot.setMinimumSize(160, 80)
    plot.getPlotItem().setContentsMargins(4, 4, 10, 4)
    ticks = font(8)
    for side in ("left", "bottom"):
        plot.getAxis(side).setStyle(tickFont=ticks, tickTextOffset=4)
        plot.getAxis(side).enableAutoSIPrefix(False)
    plot.getAxis("left").setWidth(58)
    plot.getAxis("bottom").setStyle(maxTextLevel=0)
    plot.setDownsampling(auto=True, mode="peak")
    plot.setClipToView(True)
    plot.setToolTip(f"{tooltip}\nMouse wheel: zoom in time.")
    return plot


def _apply_plot_theme(plot, colors):
    """Style plot background, border, grid, and axes from the active color palette."""
    plot.setBackground(colors["plot"])
    plot.setStyleSheet(f"border: 1px solid {colors['border']}; border-radius: 6px;")
    plot.showGrid(x=True, y=True, alpha=colors["grid"])
    for side in ("left", "bottom"):
        plot.getAxis(side).setPen(pg.mkPen(colors["text"], width=1))
        plot.getAxis(side).setTextPen(colors["text"])


# =============================================================================
# 2. Transducer selection card (with live safety/transducers/ folder watcher)
# =============================================================================

class TransducerCard(QFrame):
    """Displays the active transducer's parameters and watches the safety/transducers/ folder."""

    def __init__(self, limits, on_change, log_callback):
        """Load the transducer catalog, build readouts, and start watching `safety/transducers/`."""
        super().__init__()
        _style_card(self, "indigo")
        self.on_change = on_change
        self.log = log_callback
        self.field_tips = {}
        self.catalog = safety.TransducerCatalog()
        self.transducers, self.load_error = self._read_catalog()

        self.probe = QComboBox()
        self.probe.currentIndexChanged.connect(self._on_probe_changed)
        self.reads = {key: _read_label() for key in safety.TRANSDUCER_VALUES}

        self._build_ui(limits)
        self.fill_probes("")

        # Watch the transducers folder and every JSON file inside it for live reload.
        self.watcher = QFileSystemWatcher(self)
        self._sync_watched_paths()
        self.watcher.directoryChanged.connect(self._schedule_reload)
        self.watcher.fileChanged.connect(self._schedule_reload)

    def _read_catalog(self):
        """Return `(transducers, error_message)` from `self.catalog.load()` without raising."""
        try:
            return self.catalog.load(), ""
        except (OSError, ValueError, KeyError, TypeError) as error:
            return [], str(error)

    def _sync_watched_paths(self):
        """Ensure the transducers directory and all current JSON files are watched."""
        folder = str(safety.TRANSDUCERS_DIR)
        if os.path.isdir(folder) and folder not in self.watcher.directories():
            self.watcher.addPath(folder)
        wanted = {str(path) for path in self.catalog.files()}
        current = set(self.watcher.files())
        for stale in current - wanted:
            self.watcher.removePath(stale)
        for added in wanted - current:
            self.watcher.addPath(added)

    def _build_ui(self, limits):
        """Lay out the transducer selector combobox and read-only parameter labels."""
        medium = limits["medium"]
        section_tip = (
            f"Safety is computed in free-field {medium['name']} (rho = {medium['rho_kg_m3']} kg/m3, "
            f"c = {medium['c_m_s']} m/s), no skull, no subject data.\n"
            f"Values come from {safety.TRANSDUCERS_DIR}: edit or add a JSON file there to change them."
        )
        grid = QGridLayout(self)
        grid.setContentsMargins(16, 10, 16, 10)
        grid.setVerticalSpacing(6)
        grid.setHorizontalSpacing(8)
        grid.addWidget(label("Transducer", "section", tip=section_tip), 0, 0, 1, 2)

        probe_tip = (
            f"Transducers loaded from {safety.TRANSDUCERS_DIR.name}/.\n"
            "Only the choice is made here: edit its JSON file to change the values."
        )
        self.probe.setToolTip(probe_tip)
        self.field_tips[self.probe] = probe_tip
        grid.addWidget(label("Name", tip=probe_tip), 1, 0)
        grid.addWidget(self.probe, 1, 1)

        rows = [
            ("Frequency", self.reads["f0_mhz"], "Carrier frequency f0."),
            ("Sensitivity", self.reads["kpa_per_v"],
             "Peak pressure at the focus in water per peak volt at the transducer input.\nEvery limit is computed from it."),
            ("Focal length", self.reads["focal_mm"], "Focal distance: depth of the optional FDA derating."),
            ("Aperture", self.reads["aperture_mm"], "Aperture diameter. Information only."),
        ]
        for row_idx, (title, widget, hint) in enumerate(rows, start=2):
            widget.setToolTip(hint)
            self.field_tips[widget] = hint
            grid.addWidget(label(title, tip=hint), row_idx, 0)
            grid.addWidget(widget, row_idx, 1, Qt.AlignRight)
        grid.setColumnStretch(0, 1)

    def current(self):
        """Return the currently selected transducer dictionary (or an empty placeholder)."""
        index = self.probe.currentIndex()
        if 0 <= index < len(self.transducers):
            return self.transducers[index]
        return {"name": "", **{key: None for key in safety.TRANSDUCER_VALUES}, "measured": False, "source": ""}

    def fill_probes(self, keep_name):
        """Populate the combobox while keeping `keep_name` selected if still present."""
        self.probe.blockSignals(True)
        self.probe.clear()
        for item in self.transducers:
            self.probe.addItem(item["name"])
        names = [item["name"] for item in self.transducers]
        self.probe.setCurrentIndex(names.index(keep_name) if keep_name in names else 0)
        self.probe.blockSignals(False)
        self.paint()

    def select_by_name(self, name):
        """Select transducer by exact name without emitting change signals; return True if found."""
        names = [item["name"] for item in self.transducers]
        if name not in names:
            return False
        self.probe.blockSignals(True)
        self.probe.setCurrentIndex(names.index(name))
        self.probe.blockSignals(False)
        self.paint()
        return True

    def paint(self):
        """Refresh the readout labels and color-code unmeasured or datasheet sensitivities."""
        td = self.current()
        formats = {"f0_mhz": "{:g} MHz", "kpa_per_v": "{:.4g} kPa/V", "focal_mm": "{:g} mm", "aperture_mm": "{:g} mm"}
        for key, widget in self.reads.items():
            value = td[key]
            widget.setText(formats[key].format(value) if value is not None else "not measured" if key == "kpa_per_v" else "-")
        sens = self.reads["kpa_per_v"]
        source = f"\n\nSource:\n{td['source']}" if td["source"] else ""
        if td["kpa_per_v"] is None:
            sens.setStyleSheet(f"color: {RED}")
            sens.setToolTip(f"Set kpa_per_v for {td['name'] or 'this transducer'} in {safety.TRANSDUCERS_DIR.name}/.")
        elif not td["measured"]:
            sens.setStyleSheet(f"color: {AMBER}")
            sens.setToolTip(
                f"Datasheet value, not measured on this transducer: check it with the hydrophone, then set "
                f"kpa_per_v_measured to true in {safety.TRANSDUCERS_DIR.name}/.{source}"
            )
        else:
            sens.setStyleSheet("")
            sens.setToolTip(self.field_tips[sens] + source)
        self.probe.setToolTip(f"{self.field_tips[self.probe]}{source}")

    def _on_probe_changed(self):
        """Refresh readouts and trigger a full safety recomputation when a probe is picked."""
        self.paint()
        self.on_change()

    def _schedule_reload(self, *_):
        """Debounce rapid filesystem save events before reloading the catalog."""
        QTimer.singleShot(300, self._reload)

    def _reload(self):
        """Reload `safety/transducers/` on disk changes, keeping previous values if invalid."""
        self._sync_watched_paths()
        found, error = self._read_catalog()
        if error:
            self.log(f"{safety.TRANSDUCERS_DIR.name}/ not reloaded ({error}); previous values kept.")
            return
        if found == self.transducers:
            return
        name = self.current()["name"]
        self.transducers = found
        self.fill_probes(name)
        self.log(f"{safety.TRANSDUCERS_DIR.name}/ reloaded.")
        self.on_change()


# =============================================================================
# 3. Experiment design card (linked TR, TR_on, TR_off, blocks, acquisition)
# =============================================================================

class ExperimentCard(QFrame):
    """Linked fMRI block-design timing card keeping blocks and total acquisition time in sync."""

    def __init__(self, on_change, log_callback):
        """Create the linked TR/block/acquisition spinboxes and initialize link styling."""
        super().__init__()
        _style_card(self, "teal")
        self.on_change = on_change
        self.log = log_callback
        self.field_tips = {}

        self.tr = _make_linked_spin(self._on_edit, "tr_s", 2, 0.1, 60, UnitBox([(1e-3, " ms"), (1, " s")], 0.1))
        self.on_tr = _make_linked_spin(self._on_edit, "on_tr", 15, 1, 10000, UnitBox(floor=1, whole=True))
        self.off_tr = _make_linked_spin(self._on_edit, "off_tr", 15, 0, 10000, UnitBox(floor=1, whole=True))
        self.blocks = _make_linked_spin(self._on_edit, "blocks", 5, 1, 1000, UnitBox(floor=1, whole=True))
        self.acq = _make_linked_spin(
            self._on_edit, "acq_min", 5, 0, 10000, UnitBox([(1 / 60, " s"), (1, " min"), (60, " h")], 1 / 60)
        )
        self.acq.stepper = lambda steps: self.blocks.setValue(max(1, round(self.blocks.value()) + steps))

        self.derived = "acq_min"
        self.values = {"tr_s": 2, "on_tr": 15, "off_tr": 15, "blocks": 5, "acq_min": 5}
        self.pulses_read = _read_label()

        self._build_ui()
        self.base_hints = {key: self.field_tips[box] for key, box in self.boxes().items()}
        self.paint_links()

    def _build_ui(self):
        """Lay out the linked session fields and the pulses-per-block readout."""
        column = QVBoxLayout(self)
        column.setContentsMargins(16, 10, 16, 10)
        column.setSpacing(6)
        column.addWidget(label(
            "Experiment",
            "section",
            tip="Each block is TR on volumes of sonication, then TR off volumes of rest.\n"
                "Acquisition = blocks x (TR on + TR off) x TR.",
        ))

        linked = QFrame()
        linked.setObjectName("linked")
        linked.setToolTip("Blocks and acquisition are linked: set one, the other is computed (shown in italics).")
        grid = QGridLayout(linked)
        grid.setContentsMargins(10, 5, 6, 5)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(0, 1)

        rows = (
            ("TR", self.tr, "Repetition time of the MRI: one volume every TR."),
            ("TR<sub>on</sub>", self.on_tr, "ON part of each block, in TR: sonication = TR on x TR."),
            ("TR<sub>off</sub>", self.off_tr, "OFF part after each ON, in TR: rest = TR off x TR."),
            ("Blocks", self.blocks, "Number of ON + OFF blocks."),
            ("Acquisition", self.acq,
             "Acquisition time = blocks x (TR on + TR off) x TR, the last OFF included.\nMouse wheel: one block more or less."),
        )
        for row_idx, (text, box, hint) in enumerate(rows):
            box.setFixedWidth(100)
            hint += "" if box is self.acq else WHEEL_HINT
            self.field_tips[box] = hint
            name = label(text, tip=hint)
            color = {self.on_tr: PARAMS["tr_on"], self.off_tr: PARAMS["tr_off"]}.get(box)
            if color:
                name.setStyleSheet(f"color: {color}; font-weight: bold")
            grid.addWidget(name, row_idx, 0)
            grid.addWidget(box, row_idx, 1)
        column.addWidget(linked)

        hint = "Pulse count in one ON part = PRF x TR on x TR."
        self.pulses_read.setToolTip(hint)
        line = QHBoxLayout()
        line.setContentsMargins(11, 0, 7, 0)
        line.addWidget(label("Pulses per block", tip=hint))
        line.addStretch(1)
        line.addWidget(self.pulses_read)
        column.addLayout(line)

    def boxes(self):
        """Return the dict mapping session keys to their UnitBox widgets."""
        return {"tr_s": self.tr, "on_tr": self.on_tr, "off_tr": self.off_tr, "blocks": self.blocks, "acq_min": self.acq}

    def durations(self):
        """Return ON, OFF, and total acquisition durations in seconds."""
        return timing.SessionSchedule.durations(
            self.tr.value(), round(self.on_tr.value()), round(self.off_tr.value()), round(self.blocks.value())
        )

    def paint_links(self):
        """Italicise blocks or acquisition depending on which field is currently derived."""
        notes = {
            "blocks": "Computed from the acquisition time, rounded to whole blocks.",
            "acq_min": "Computed: blocks x (TR on + TR off) x TR.",
        }
        for key, box in self.boxes().items():
            is_derived = key == self.derived
            box.setProperty("derived", is_derived)
            repolish(box)
            note = notes[key] if is_derived else "Set by you." if key in notes else ""
            self.field_tips[box] = f"{self.base_hints[key]}\n{note}".strip()
            box.setToolTip(self.field_tips[box])

    def apply_values(self, session_dict):
        """Programmatically load a validated session dictionary (used by shot import)."""
        for key, box in self.boxes().items():
            box.blockSignals(True)
            box.setValue(session_dict[key])
            box.blockSignals(False)
        self.derived = "acq_min"
        self.values = dict(session_dict)
        self.paint_links()

    def set_pulses(self, count):
        """Display the computed pulse count per ON block."""
        self.pulses_read.setText(str(count))

    def set_issues(self, issues):
        """Highlight invalid boxes in red and append the error message to their tooltip."""
        for box in self.boxes().values():
            issue = issues.get(box, "")
            box.setProperty("invalid", bool(issue))
            box.setToolTip(f"{self.field_tips[box]}\n\n⚠ {issue}" if issue else self.field_tips[box])
            repolish(box)

    def _on_edit(self, key):
        """Recompute linked blocks/acquisition after editing `key`, reverting impossible inputs."""
        boxes = self.boxes()
        current = {name: box.value() for name, box in boxes.items()}
        result, derived = timing.SessionSchedule.update(current, key, self.derived)
        if result is None:
            result = self.values
            self.log(f"Experiment: {SESSION_NAMES[key]} {current[key]:g} is not possible, put back.")
        else:
            self.derived = derived
            self.values = result
        for name, box in boxes.items():
            box.blockSignals(True)
            box.setValue(result[name])
            box.blockSignals(False)
        self.paint_links()
        self.on_change()


# =============================================================================
# 4. Single-pulse parameter bar (linked PRF, T_RF, T_gap, duty + Tukey & voltage)
# =============================================================================

class PulseBar(QFrame):
    """Top control strip for single-pulse timing, Tukey window alpha, and transducer voltage."""

    def __init__(self, on_change):
        """Create linked pulse spinboxes, Tukey alpha, and transducer voltage controls."""
        super().__init__()
        _style_card(self, "blue")
        self.on_change = on_change
        self.field_tips = {}
        self.order = ["on_ms", "prf_hz"]

        time_units = [(1e-3, " µs"), (1, " ms"), (1e3, " s")]
        self.prf = _make_linked_spin(self._on_pulse_edit, "prf_hz", 10, 0, 1e5, UnitBox([(1, " Hz"), (1e3, " kHz")], 0.01))
        self.pulse = _make_linked_spin(self._on_pulse_edit, "on_ms", 10, 0, 1e5, UnitBox(time_units, 1e-3))
        self.off = _make_linked_spin(self._on_pulse_edit, "off_ms", 90, 0, 1e6, UnitBox(time_units, 1e-3))
        self.duty = _make_linked_spin(self._on_pulse_edit, "duty_pct", 10, 0, 100, UnitBox([(1, " %")], 1e-3))

        self.drive = self._make_spin(0, 0, 1000, UnitBox([(1e-3, " mV"), (1, " V")], 0.01))
        self.tukey = self._make_spin(0.5, 0, 1, UnitBox(floor=1e-3))

        self._build_ui()
        self.base_hints = {key: self.field_tips[box] for key, box in self.linked_boxes().items()}
        self.paint_links()

    def _make_spin(self, value, low, high, box):
        """Configure a standalone (unlinked) spinbox connected directly to `self.on_change`."""
        box.setRange(low, high)
        box.setValue(value)
        box.valueChanged.connect(self.on_change)
        box.setToolTip(WHEEL_HINT)
        return box

    def _build_ui(self):
        """Lay out the wrapping FlowLayout strip with linked pulse fields and drive controls."""
        row = FlowLayout(self, spacing=12, line=6)
        row.setContentsMargins(12, 8, 12, 8)
        row.addWidget(label(
            "Single pulse",
            "section",
            tip="PRF, T_RF, T_gap and duty cycle are linked: editing one recomputes the others,\n"
                "keeping the one edited just before.",
        ))

        linked = QFrame()
        linked.setObjectName("linked")
        linked.setToolTip("Linked: set any two, the other two are computed (shown in italics).")
        group = FlowLayout(linked, spacing=6, line=4)
        group.setContentsMargins(6, 3, 10, 3)
        row.addWidget(linked)

        linked_set = set(self.linked_boxes().values())
        specs = (
            ("PRF", self.prf, "Pulse repetition frequency = 1 / (T_RF + T_gap)."),
            ("T<sub>RF</sub>", self.pulse, "RF burst duration: one pulse."),
            ("T<sub>gap</sub>", self.off, "Silence between two RF bursts."),
            ("Duty cycle", self.duty, "Duty cycle = T_RF / (T_RF + T_gap)."),
            ("Tukey α", self.tukey,
             "Tukey window of each pulse: alpha is the fraction of the pulse in cosine ramps,\n"
             "0 = rectangular, 1 = Hann. The FDA limits still assume a rectangular pulse."),
            ("Transducer voltage", self.drive,
             "Peak voltage of the RF sine at the transducer input, on the 50 ohm cable after the amplifier.\n"
             "Not the generator amplitude: that one is multiplied by the amplifier gain."),
        )
        for text, widget, hint in specs:
            hint += WHEEL_HINT
            widget.setToolTip(hint)
            self.field_tips[widget] = hint
            widget.setProperty("compact", True)
            sample = {self.duty: "00.00 %", self.tukey: "0.000"}.get(widget, "000.0 kHz")
            widget.setFixedWidth(widget.fontMetrics().horizontalAdvance(sample) + 22)
            name = label(text, tip=hint)
            color = {self.prf: PARAMS["pri"], self.pulse: PARAMS["on"], self.off: PARAMS["gap"]}.get(widget)
            if color:
                name.setStyleSheet(f"color: {color}; font-weight: bold")
            parts = ([label("·", "link")] if widget in (self.pulse, self.off, self.duty) else []) + [name, widget]
            (group if widget in linked_set else row).addWidget(pair(*parts))

    def linked_boxes(self):
        """Return the dict mapping the 4 linked pulse keys to their UnitBox widgets."""
        return {"prf_hz": self.prf, "on_ms": self.pulse, "off_ms": self.off, "duty_pct": self.duty}

    def all_boxes(self):
        """Return all pulse bar spinboxes eligible for invalid-state highlighting."""
        return (self.drive, self.pulse, self.prf, self.off, self.duty)

    def paint_links(self):
        """Italicise the two linked pulse fields currently derived from the two edited last."""
        names = {"prf_hz": "PRF", "on_ms": "T_RF", "off_ms": "T_gap", "duty_pct": "duty cycle"}
        inputs = self.order[:2]
        for key, box in self.linked_boxes().items():
            is_derived = key not in inputs
            box.setProperty("derived", is_derived)
            repolish(box)
            note = f"Computed from {names[inputs[0]]} and {names[inputs[1]]}." if is_derived else "Set by you."
            self.field_tips[box] = f"{self.base_hints[key]}\n{note}"
            box.setToolTip(self.field_tips[box])

    def apply_values(self, pulse_dict, drive_v, tukey_alpha=None):
        """Programmatically load validated pulse parameters (used by shot import)."""
        updates = [(box, pulse_dict[key]) for key, box in self.linked_boxes().items()] + [(self.drive, drive_v)]
        if tukey_alpha is not None:
            updates.append((self.tukey, tukey_alpha))
        for box, value in updates:
            box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(False)
        self.order = ["on_ms", "prf_hz"]
        self.paint_links()

    def set_issues(self, issues):
        """Highlight invalid boxes in red and append the error message to their tooltip."""
        for box in self.all_boxes():
            issue = issues.get(box, "")
            box.setProperty("invalid", bool(issue))
            box.setToolTip(f"{self.field_tips[box]}\n\n⚠ {issue}" if issue else self.field_tips[box])
            repolish(box)

    def _on_pulse_edit(self, key):
        """Recompute linked PRF/T_RF/T_gap/duty values after editing `key`."""
        boxes = self.linked_boxes()
        current = {name: box.value() for name, box in boxes.items()}
        result = timing.PulseTiming.update(current, key, current[key], self.order)[0]
        if result is not None:
            for name, box in boxes.items():
                if name != key:
                    box.blockSignals(True)
                    box.setValue(result[name])
                    box.blockSignals(False)
            self.order = [key] + [name for name in self.order if name != key]
            self.paint_links()
        self.on_change()


# =============================================================================
# 5. FDA limits card (MI, ISPPA, ISPTA gauges + optional derating + Max buttons)
# =============================================================================

class LimitsCard(QFrame):
    """Displays FDA MI, ISPPA, and ISPTA values, ratio gauges, derating toggle, and Max buttons."""

    def __init__(self, limits, on_derate_toggle, on_go_to_max):
        """Build the derating checkbox and MI / ISPPA / ISPTA gauge rows."""
        super().__init__()
        _style_card(self, "amber")
        self.limits = limits
        self.readouts = {}
        self.max_buttons = {}
        self._build_ui(on_derate_toggle, on_go_to_max)

    def _build_ui(self, on_derate_toggle, on_go_to_max):
        """Lay out the header, derating toggle, metric rows, progress gauges, and Max buttons."""
        grid = QGridLayout(self)
        grid.setContentsMargins(14, 10, 12, 10)
        grid.setVerticalSpacing(3)
        grid.setHorizontalSpacing(4)
        tip = "Computed in free-field water from the pressure per volt and the transducer voltage. Bar: fraction of the limit."
        self.title = label(f"{self.limits.get('name', 'FDA')} limits", "section", tip=tip)
        grid.addWidget(self.title, 0, 0, 1, 3, Qt.AlignLeft)

        self.derate_box = QCheckBox(f"{self.limits.get('derating_db_cm_mhz', 0.3):g} dB/cm/MHz")
        self.derate_box.toggled.connect(on_derate_toggle)
        grid.addWidget(self.derate_box, 0, 2, 1, 4, Qt.AlignRight)
        grid.setRowMinimumHeight(1, 4)

        for index, key in enumerate(safety.KEYS):
            row = 2 + 3 * index
            lim = self.limits["limits"][key]
            unit = f" {lim['unit'].replace('cm2', 'cm²')}" if lim["unit"] else ""
            name = label(lim["label"])
            name.setMinimumWidth(
                max(name.fontMetrics().horizontalAdvance(f"{item['label']}.3") for item in self.limits["limits"].values()) + 2
            )
            value = label("-", bold=True)
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            value.setMinimumWidth(value.fontMetrics().horizontalAdvance("0000000") + 2)
            limit_lbl = label(safety.limit_text(lim), "muted")
            gauge = Gauge()
            foot = label("", "muted", size=8)
            foot.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            foot.setMinimumWidth(foot.fontMetrics().horizontalAdvance("10000 %"))
            button = QPushButton("Max", clicked=lambda _, metric=key: on_go_to_max(metric))
            button.setProperty("role", "ghost")
            button.setProperty("scale", "tiny")

            for column, widget in enumerate((name, value, limit_lbl)):
                grid.addWidget(widget, row, column)
            grid.addWidget(foot, row, 4)
            grid.addWidget(button, row, 5, 2, 1, Qt.AlignVCenter)
            grid.addWidget(gauge, row + 1, 0, 1, 5)
            if index < len(safety.KEYS) - 1:
                grid.setRowMinimumHeight(row + 2, 6)
            self.max_buttons[key] = button
            self.readouts[key] = {"row": (name, value, limit_lbl, gauge, foot), "value": value, "gauge": gauge, "foot": foot,
                                  "limit": limit_lbl}
        grid.setColumnStretch(3, 1)

    def set_limits(self, limits):
        """Switch the card to another limits set (FDA or phantom): title and the three printed ceilings."""
        self.limits = limits
        self.title.setText(f"{limits.get('name', 'FDA')} limits".upper())
        for key in safety.KEYS:
            lim = limits["limits"][key]
            unit = f" {lim['unit'].replace('cm2', 'cm²')}" if lim["unit"] else ""
            self.readouts[key]["limit"].setText(safety.limit_text(lim))

    @staticmethod
    def level_color(ratio, colors):
        """Return green (<= 80 %), amber (80-100 %), or red (> 100 %) for a limit ratio."""
        if ratio > 1:
            return RED
        if ratio > 0.8:
            return AMBER
        return colors["ok"]

    def apply_theme(self, colors):
        """Update the background track color of all three FDA limit gauges."""
        for row in self.readouts.values():
            row["gauge"].track = QColor(colors["track"])

    def paint(self, result, transducer, colors):
        """Update every FDA metric readout, gauge fill, .3 derating suffix, and Max button tooltip."""
        measured = transducer["kpa_per_v"] is not None
        calibrated = measured and not result["errors"]
        alpha = self.limits.get("derating_db_cm_mhz", 0.3)
        derated = result["derating"] < 1

        self.derate_box.setEnabled(transducer["focal_mm"] is not None)
        self.derate_box.setToolTip(
            f"Derate by {alpha:g} dB/cm/MHz at the focal depth, as the FDA defines MI, ISPPA.3 and ISPTA.3.\n"
            "Off: values in water, stricter."
            if transducer["focal_mm"]
            else "Needs focal_mm of the transducer."
        )

        for key, button in self.max_buttons.items():
            name = self.limits["limits"][key]["label"]
            button.setEnabled(calibrated and math.isfinite(result["vmax"][key]))
            if not button.isEnabled():
                button.setToolTip("Needs the pressure per volt and a complete protocol.")
                continue
            tip = f"Go to max: sets the transducer voltage where {name} reaches its limit, {result['vmax'][key]:.2f} V."
            if key != result["binding"]:
                binding_label = self.limits["limits"][result["binding"]]["label"]
                tip += (
                    f"\nAbove the {self.limits.get('name', 'FDA')} max ({result['v_threshold']:.2f} V): "
                    f"{binding_label} would be exceeded and Start refused."
                )
            button.setToolTip(tip)

        for key in ("isppa", "ispta"):
            self.readouts[key]["row"][0].setText(self.limits["limits"][key]["label"] + (".3" if derated else ""))

        note = f"p = sensitivity x transducer voltage = {result['pressure_mpa']:.3f} MPa in water.\n"
        if derated:
            note += (
                f"Derated at {transducer['focal_mm']:g} mm: "
                f"p.3 = p x 10^(-{alpha:g} f0 z / 20) = {result['derated_mpa']:.3f} MPa.\n"
            )
        formulas = DERATED_FORMULAS if derated else FORMULAS
        for key in safety.KEYS:
            if not calibrated:
                why = f"Needs kpa_per_v in {safety.TRANSDUCERS_DIR.name}/." if not measured else "Incomplete protocol."
                self._paint_row(key, "-", colors["muted"], None, why)
                continue
            lim = self.limits["limits"][key]
            ratio = result["ratio"][key]
            if lim["max"] is None:
                hw = self.limits.get("hardware", {})
                tip = (
                    f"{note}{formulas[key]}\nNo ceiling in this mode: only the hardware ceiling applies"
                    + (f" ({hw['max_peak_power_w']:g} W peak into {hw['load_ohm']:g} ohm = {result['vmax'][key]:.2f} V)." if hw else ".")
                )
                self._paint_row(key, fmt(result[key]), colors["text"], None, tip)
                continue
            tip = (
                f"{note}{formulas[key]}\n"
                f"Limit {lim['max']:g} {lim['unit']}".rstrip() + ".\n"
                f"Max transducer voltage for this limit: {result['vmax'][key]:.2f} V."
            )
            self._paint_row(key, fmt(result[key]), self.level_color(ratio, colors), ratio, tip)

    def _paint_row(self, key, text, color, ratio, tip):
        """Update value text, color, gauge ratio, percentage label, and tooltips for one metric."""
        row = self.readouts[key]
        row["value"].setText(text)
        row["value"].setStyleSheet(f"color: {color}")
        row["gauge"].set_value(ratio or 0, color)
        row["foot"].setText("" if ratio is None else f"{100 * ratio:.0f} %")
        for widget in row["row"]:
            widget.setToolTip(tip)


# =============================================================================
# 6. Pulse shape and experiment timeline plot cards
# =============================================================================

class PulsePlotCard(QFrame):
    """Planned Tukey-windowed RF envelope over 2.5 PRF periods with FDA voltage threshold lines."""

    TOOLTIP = (
        "Planned drive envelope, shaped by the Tukey window.\n"
        "Red dashed: ± max voltage before a FDA limit is exceeded.\n"
        "Blue dashed: shape only, while the transducer voltage is 0 V."
    )

    def __init__(self):
        """Create the pulse shape plot, empty note overlay, and T_RF / T_gap / PRI arrows."""
        super().__init__()
        _style_card(self, "blue")
        self.limit_name = "FDA"
        self.curves = []
        self.lines = []

        box = QVBoxLayout(self)
        box.setContentsMargins(14, 10, 14, 12)
        box.setSpacing(6)
        top = QHBoxLayout()
        top.addWidget(label("Pulse shape", "section", tip="Planned envelope of the transducer voltage over 2.5 PRF periods."))
        box.addLayout(top)

        self.plot = _create_plot(self.TOOLTIP)
        self.plot.getPlotItem().setContentsMargins(4, 8, 10, 4)
        self.note = pg.TextItem("", anchor=(0.5, 0.5))
        self.plot.addItem(self.note, ignoreBounds=True)
        self.dims = [Dimension(self.plot) for _ in range(3)]
        box.addWidget(self.plot, 1)

    def apply_theme(self, colors):
        """Apply theme background, grid, and axis colors to the pulse plot."""
        _apply_plot_theme(self.plot, colors)

    def _ensure_pool(self, curve_count, line_count):
        """Grow the reusable curve and threshold-line item pools on demand."""
        while len(self.curves) < curve_count:
            curve = self.plot.plot(antialias=True)
            curve.setZValue(2)
            self.curves.append(curve)
        while len(self.lines) < line_count:
            line = pg.InfiniteLine(
                angle=0,
                movable=False,
                label=" ",
                labelOpts={"position": 0.98, "anchors": [(1, 1), (1, 1)]},
            )
            line.label.setFont(font(8, True))
            self.plot.addItem(line)
            self.lines.append(line)

    def _render_layer(self, curves, lines, pen, line_color, xs, ys, labels, colors):
        """Update pooled curve and dashed threshold-line items without rebuilding plot objects."""
        self._ensure_pool(len(curves), len(lines))
        for index, curve in enumerate(self.curves):
            visible = index < len(curves)
            curve.setVisible(visible)
            if visible:
                x, y = curves[index]
                curve.setData(np.asarray(x) * xs, np.asarray(y) * ys)
                curve.setPen(pen)
        fill = QColor(colors["plot"])
        fill.setAlpha(225)
        for index, line in enumerate(self.lines):
            visible = index < len(lines)
            line.setVisible(visible)
            if visible:
                line.setPos(lines[index] * ys)
                line.setPen(pg.mkPen(line_color, width=1.4, style=Qt.DashLine))
                line.label.setFormat(labels[index] if index < len(labels) else "")
                line.label.setColor(line_color)
                line.label.fill = pg.mkBrush(fill)

    def draw(self, protocol, result, pulse_box, off_box, colors):
        """Redraw envelope curves, ± FDA voltage ceiling, and T_RF / T_gap / PRI arrows."""
        style = {"color": colors["text"], "font-size": "9pt"}
        if not signals.PulseEnvelope.is_valid(protocol):
            self._render_layer([], [], None, RED, 1, 1, (), colors)
            for dim in self.dims:
                dim.show(False)
            self.plot.setXRange(0, 1, padding=0)
            self.plot.setYRange(0, 1, padding=0)
            self.note.setText("Set f0, PRF and T_RF", color=colors["muted"])
            self.note.setPos(0.5, 0.5)
            self.plot.setLabel("bottom", "Time (ms)", **style)
            self.plot.setLabel("left", "Transducer voltage (V)", **style)
            return

        self.note.setText("")
        threshold = result["v_threshold"]
        lines = [threshold, -threshold] if math.isfinite(threshold) and threshold > 0 else []
        reach = max([protocol["drive_v"]] + [abs(value) for value in lines]) or 1.0
        shape_only = protocol["drive_v"] <= 0
        amplitude = 0.5 * reach if shape_only else protocol["drive_v"]
        spec = signals.PulseEnvelope.plot_spec(dict(protocol, drive_v=amplitude), result)
        pen = (
            pg.mkPen(colors["primary"], width=1.6, style=Qt.DashLine)
            if shape_only
            else pg.mkPen(colors["primary"], width=2.2)
        )
        xs, ys = 1000, 1
        labels = [f"{self.limit_name} max {threshold:.2f} V"] if lines else []
        self._render_layer(spec["curves"], lines, pen, RED, xs, ys, labels, colors)
        self.plot.setXRange(*(value * xs for value in spec["xrange"]), padding=0)
        self.plot.setYRange(-1.15 * reach * ys, 2.1 * reach * ys, padding=0)

        fill = QColor(colors["plot"])
        fill.setAlpha(225)
        width = protocol["pulse_ms"] / 1000
        period = 1 / protocol["prf_hz"]
        gap = period - width
        self.dims[0].set(0, width * xs, 1.12 * amplitude * ys, f"T<sub>RF</sub> = {pulse_box.textFromValue(protocol['pulse_ms'])}", PARAMS["on"], fill)
        if gap > 0:
            self.dims[2].set(width * xs, period * xs, 0.45 * amplitude * ys, f"T<sub>gap</sub> = {off_box.textFromValue(1000 * gap)}", PARAMS["gap"], fill, center=True)
        else:
            self.dims[2].show(False)
        self.dims[1].set(0, period * xs, 1.65 * reach * ys, f"PRI = {off_box.textFromValue(1000 * period)}", PARAMS["pri"], fill, center=True)
        self.plot.setLabel("bottom", "Time (ms)", **style)
        self.plot.setLabel("left", "Transducer voltage (V)", **style)


class ExperimentPlotCard(QFrame):
    """Square-wave timeline of all ON/OFF blocks across the MRI acquisition."""

    TOOLTIP = "Experiment design: ON blocks of pulsed sonication separated by OFF rests."

    def __init__(self, on_resize):
        """Create the ON/OFF timeline plot and preallocate block-label text items."""
        super().__init__()
        _style_card(self, "teal")
        self._last_labels = None

        box = QVBoxLayout(self)
        box.setContentsMargins(14, 10, 14, 12)
        box.setSpacing(8)
        self.plot = _create_plot(self.TOOLTIP)
        self.plot.setMinimumHeight(80)
        self.plot.getAxis("left").setTicks([[(0, "OFF"), (1, "ON")]])
        self.plot.setYRange(-0.25, 1.25, padding=0)
        self.plot.getViewBox().sigResized.connect(on_resize)

        self.curve = self.plot.plot()
        self.texts = []
        for _ in range(40):
            text = pg.TextItem("", anchor=(0.5, 0.5))
            self.plot.addItem(text, ignoreBounds=True)
            self.texts.append(text)
        box.addWidget(self.plot, 1)

    def apply_theme(self, colors):
        """Apply theme background, grid, and axis colors to the experiment timeline plot."""
        _apply_plot_theme(self.plot, colors)

    def _set_labels(self, bottom, left, note, colors):
        """Update title and axis labels only when text or color changes."""
        key = (bottom, left, note, colors["text"])
        if self._last_labels == key:
            return
        self._last_labels = key
        extra = f"<span style='color:{colors['muted']}; font-weight:normal'>&nbsp;&nbsp;·&nbsp;&nbsp;{note}</span>" if note else ""
        self.plot.setTitle(f"<b>Experiment</b>{extra}", color=colors["text"], size="10pt")
        self.plot.getPlotItem().titleLabel.setMinimumWidth(0)
        style = {"color": colors["text"], "font-size": "9pt"}
        self.plot.setLabel("bottom", bottom, **style)
        self.plot.setLabel("left", left, **style)

    def draw(self, durations, on_tr, off_tr, blocks, colors):
        """Redraw the ON/OFF sequence and hide block captions when they no longer fit."""
        on, off = durations["on_s"], durations["off_s"]
        for text in self.texts:
            text.setText("")
        unit = 60 if durations["total_s"] >= 120 else 1
        end = durations["total_s"] / unit
        t, y = [-0.04 * end], [0]
        for index in range(blocks):
            start = index * (on + off) / unit
            t += [start, start, start + on / unit, start + on / unit]
            y += [0, 1, 1, 0]

        spans = []
        for index in range(min(blocks, len(self.texts) // 2)):
            start = index * (on + off) / unit
            spans.append((start + on / unit / 2, on / unit, f"ON {on_tr:g} TR<br>{on:g} s", PARAMS["tr_on"]))
            if off > 0:
                spans.append((start + (on + off / 2) / unit, off / unit, f"OFF {off_tr:g} TR<br>{off:g} s", PARAMS["tr_off"]))

        pixels_per_unit = self.plot.getViewBox().width() / max(end * 1.02 + 0.04 * end, 1e-9)
        for (x, width, html, color), item in zip(spans, self.texts):
            item.setHtml(f"<span style='color:{color}'>{html}</span>")
            doc = item.textItem.document()
            option = doc.defaultTextOption()
            option.setAlignment(Qt.AlignHCenter)
            doc.setDefaultTextOption(option)
            doc.setTextWidth(-1)
            doc.setTextWidth(doc.idealWidth())
            if width * pixels_per_unit < doc.idealWidth() + 6:
                item.setText("")
                continue
            item.updateTextPos()
            item.setPos(x, 0.5)

        t.append(end)
        y.append(0)
        color = QColor(PARAMS["tr_on"])
        fill = QColor(color)
        fill.setAlpha(110)
        self.curve.setData(t, y, pen=pg.mkPen(color, width=2), fillLevel=0, brush=fill)
        self.plot.setXRange(t[0], end * 1.02, padding=0)
        unit_name = "min" if unit == 60 else "s"
        summary = f"{blocks} block{'s' if blocks > 1 else ''}, {blocks * on / unit:g} {unit_name} of sonication"
        self._set_labels(f"Time ({unit_name})", "Emission", summary, colors)


# =============================================================================
# 7. Collapsible session log panel + footer strip
# =============================================================================

class LogDock:
    """Manages the collapsible session log drawer, its footer preview bar, and Ctrl+L toggle."""

    def __init__(self, parent, on_export_report, on_open_reports):
        """Create the expandable log panel, secondary-tab dock, footer strip, and Ctrl+L shortcut."""
        self.lines = []
        self.height = 130
        self.is_open = False

        # Expandable log panel (moved dynamically between Console graph splitter and bottom dock).
        self.panel = QFrame()
        self.panel.setObjectName("logpanel")
        box = QVBoxLayout(self.panel)
        box.setContentsMargins(10, 8, 10, 8)
        box.setSpacing(6)
        top = QHBoxLayout()
        top.addWidget(label("Log", "section"))
        top.addStretch(1)
        export_btn = QPushButton("Export report", clicked=on_export_report)
        export_btn.setToolTip("Saves the session as JSON in the reports folder.")
        folder_btn = QPushButton("Open folder", clicked=on_open_reports)
        folder_btn.setToolTip("Opens the reports folder.")
        for button in (export_btn, folder_btn):
            button.setProperty("role", "ghost")
            button.setProperty("scale", "small")
            top.addWidget(button)
        box.addLayout(top)
        self.view = QPlainTextEdit(readOnly=True)
        self.view.setFont(font(9, mono=True))
        box.addWidget(self.view, 1)
        self.panel.setMinimumHeight(90)
        self.panel.hide()

        # Dock container used when another tab (MBN, Board, Calibration) is active.
        self.dock = QWidget()
        self.dock.setObjectName("page")
        self.dock.setMinimumHeight(100)
        QVBoxLayout(self.dock).setContentsMargins(10, 0, 10, 10)
        self.dock.hide()

        # Always-visible footer showing the newest log line.
        self.footer = QFrame()
        self.footer.setObjectName("footer")
        row = QHBoxLayout(self.footer)
        row.setContentsMargins(12, 2, 8, 2)
        self.last_label = label("", "muted")
        self.last_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.last_label.setCursor(Qt.PointingHandCursor)
        self.last_label.setToolTip("Last log entry. Click to show the full log.")
        self.button = QPushButton("Log ▴")
        self.button.setProperty("role", "ghost")
        self.button.setProperty("scale", "small")
        self.button.setToolTip("Shows or hides the session log (Ctrl+L).")
        row.addWidget(self.last_label, 1)
        row.addWidget(self.button)

        self._shortcut = QShortcut(QKeySequence("Ctrl+L"), parent, context=Qt.WindowShortcut)

    def bind_toggle(self, callback):
        """Connect footer click, toggle button, and Ctrl+L shortcut to `callback`."""
        self.last_label.mousePressEvent = lambda _: callback()
        self.button.clicked.connect(callback)
        self._shortcut.activated.connect(callback)

    def append(self, text):
        """Prepend a timestamped line (keeping the newest 200 entries)."""
        self.lines.insert(0, f"{datetime.now():%H:%M:%S}  {text}")
        del self.lines[200:]
        self.view.setPlainText("\n".join(self.lines))
        self.last_label.setText(self.lines[0])

    def record_height(self):
        """Save the user-dragged height of the log panel while it is open."""
        if self.panel.isVisible():
            self.height = self.panel.height()

    def toggle(self, on_console, graph_split, body):
        """Flip open/closed state, update button arrow, and reposition the drawer."""
        self.is_open = not self.is_open
        self.button.setText("Log ▾" if self.is_open else "Log ▴")
        self.place(on_console, graph_split, body)

    def place(self, on_console, graph_split, body):
        """Place the log under the graphs on the Console tab, or across the bottom on other tabs."""
        if on_console and self.panel.parent() is not graph_split:
            graph_split.addWidget(self.panel)
            graph_split.setCollapsible(2, False)
        elif not on_console and self.panel.parent() is not self.dock:
            self.dock.layout().addWidget(self.panel)
        self.dock.setVisible(self.is_open and not on_console)
        self.panel.setVisible(self.is_open)
        graph_split.fixed[self.panel] = self.height
        body.fixed[self.dock] = self.height + 10
        QApplication.processEvents()
        graph_split.refit()
        body.refit()
