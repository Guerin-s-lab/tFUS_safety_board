"""Main window of the tFUS safety console: wires parameter cards, plots, safety checks, and tabs.

Structure of this file:
1. `EmissionState` — tracks simulated shot lifecycle (`STANDBY`, `WAITING`, `FIRING`, `DONE`, `CUT`).
2. `Console` — top-level Qt main window organized into:
   - Window shell, header bar, and Console tab layout
   - Log drawer delegation
   - Protocol assembly and real-time safety recomputation
   - Emission state machine, MRI trigger wait, and emergency stop
   - Start confirmation view, shot JSON import/export, and session reports
   - Theme application and clean shutdown
3. `main` — application entry point.
"""

import json
import math
import sys
import time
from datetime import datetime

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QHBoxLayout, QInputDialog, QLineEdit, QMainWindow, QMessageBox,
    QPushButton, QScrollArea, QSizePolicy, QSplitter, QStackedWidget, QTabBar, QVBoxLayout, QWidget,
)
import pyqtgraph as pg

import calibration
import safety
import shot_dialog
import signals
import timing
from board_view import BoardPanel
from calibration_view import CalibrationPanel
from console_panels import (
    ExperimentCard, ExperimentPlotCard, LimitsCard, LogDock, PulseBar, PulsePlotCard, TransducerCard,
)
from mbn_view import MbnPanel
from theme import Theme
from widgets import ProportionalSplitter, fmt, font, label, repolish, tint

PHASE_TONES = {"STANDBY": "info", "WAITING": "warn", "FIRING": "ok", "DONE": "info", "CUT": "bad"}
SHOT_KEYS = ("prf_hz", "pulse_ms", "drive_v", "tr_s", "on_tr", "off_tr", "blocks")
SHOT_FOLDER = safety.ROOT / "protocols"
REPORTS_FOLDER = safety.ROOT / "reports"
# Phantom mode raises the MI / ISPPA / ISPTA ceilings for phantom and water-tank tests. The password is a
# guard against an accidental click, not a security control: the firmware image decides what the board allows.
PHANTOM_PASSWORD = "admin"


def finite(value):
    """Recursively replace non-finite floats (NaN/inf) with None for valid JSON export."""
    if isinstance(value, dict):
        return {key: finite(item) for key, item in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class EmissionState:
    """Tracks the simulated shot lifecycle (STANDBY -> WAITING -> FIRING -> DONE / CUT)."""

    def __init__(self):
        """Initialize the emission controller in STANDBY with no active shot or fault."""
        self.firing = False
        self.waiting = False
        self.wait_tr = -1
        self.emitting = False
        self.phase = "STANDBY"
        self.outcome = ""
        self.note = ""
        self.refused = False
        self.confirming = False
        self.t0 = 0.0


class Console(QMainWindow):
    """Top-level operator window coordinating safety evaluation, emission interlocks, and hardware tabs."""

    def __init__(self):
        """Initialize evaluator, tabs, log drawer, 10 Hz monitor clock, and startup audit log."""
        super().__init__()
        pg.setConfigOptions(antialias=True)

        # Core state: FDA evaluator, theme palette, emission state machine, and calibration records.
        self.fda_evaluator = safety.SafetyEvaluator.from_file()
        self.phantom_evaluator = safety.SafetyEvaluator.from_file(safety.PHANTOM_LIMITS_FILE)
        self.phantom = False
        self.evaluator = self.fda_evaluator
        self.limits = self.evaluator.limits
        self.theme = Theme()
        self.colors = self.theme.colors
        self.state = EmissionState()
        self.result = None

        self.setWindowTitle("tFUS safety console")
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1600, int(0.9 * screen.width())), min(960, int(0.9 * screen.height())))

        # Build collapsible log dock first so every tab can log during initialization.
        self.log_dock = LogDock(self, self.export_report, self.open_reports)
        self.log_dock.bind_toggle(self.toggle_log)

        # Build secondary tabs (MBN neuronavigation, STM32 safety board, bench calibration).
        self.mbn_panel = MbnPanel(
            self.log, on_read_callback=self.recompute,
            transducer_provider=lambda: self.transducer_card.current() if hasattr(self, "transducer_card") else {})
        self.board = BoardPanel(self.board_scene, self.log)
        self.board.trigger_sink = self.on_mri_trigger

        self.calibrations = calibration.Store()
        calibrations_loaded = self.calibrations.load()
        self.calibration = CalibrationPanel(
            self.calibrations,
            lambda: self.board.last,
            lambda: self.board.last["profile_id"] if self.board.last else None,
            self.log,
        )
        self.board.status_sink = self.calibration.feed

        # Assemble main window layout: header bar + tabbed workspace + collapsible log footer.
        self._build_shell()

        # 10 Hz tick advances simulated emission and monitors hardware fault interlocks.
        self.clock = QTimer(self, interval=100, timeout=self.on_tick)
        self.clock.start()

        self.apply_style()
        # Size the left column for the widest limits text (phantom), so switching modes never shifts or clips it.
        self.limits_card.set_limits(self.phantom_evaluator.limits)
        self.fit_side()
        self.limits_card.set_limits(self.limits)
        self.show_page(self.tab_bar.currentIndex())
        self.console_split.setSizes([self.side.minimumWidth(), 10000])

        # Startup audit log entries.
        self.log(f"Console ready. {self.limits['source']}.")
        done, total = self.calibrations.counts()
        if calibrations_loaded:
            self.log(f"Calibration file loaded: {done} of {total} steps passed.")
        elif self.calibrations.error:
            self.log(self.calibrations.error)
        else:
            self.log("No calibration file yet: the Calibration tab guides each bench calibration.")
        if self.transducer_card.load_error:
            self.log(
                f"{safety.TRANSDUCERS_DIR.name}/ unreadable ({self.transducer_card.load_error}): no transducer available."
            )

    # =========================================================================
    # 1. Window shell, header bar, and Console tab layout
    # =========================================================================

    def _build_shell(self):
        """Assemble the tab bar, stacked pages, bottom log dock, and central scroll frame."""
        root = QWidget()
        root.setObjectName("page")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.tab_bar = QTabBar()
        self.tab_bar.setDrawBase(False)
        self.tab_bar.setUsesScrollButtons(True)
        self.tab_bar.setElideMode(Qt.ElideNone)
        self.tab_pages = QStackedWidget()

        tabs = (
            (self._build_console_tab(), "Console"),
            (self.mbn_panel, "Neuronavigation (MBN)"),
            (self.board, "Safety board (STM32)"),
            (self.calibration, "Calibration"),
        )
        for page, title in tabs:
            self.tab_bar.addTab(title)
            self.tab_pages.addWidget(page)
        self.tab_bar.currentChanged.connect(self.show_page)
        self.tab_bar.currentChanged.connect(self.place_log)

        self.body = ProportionalSplitter()
        self.body.setHandleWidth(4)
        self.body.setObjectName("page")
        self.body.addWidget(self.tab_pages)
        self.body.addWidget(self.log_dock.dock)
        self.body.setCollapsible(0, False)
        self.body.setCollapsible(1, False)
        self.body.fixed[self.log_dock.dock] = self.log_dock.height + 10
        self.body.splitterMoved.connect(self._on_log_dragged)
        self.graph_split.splitterMoved.connect(self._on_log_dragged)

        scroll = QScrollArea()
        scroll.setWidget(self.body)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.viewport().setObjectName("page")

        layout.addWidget(self._build_header())
        layout.addWidget(self.phantom_banner)
        layout.addWidget(scroll, 1)
        layout.addWidget(self.log_dock.footer)
        self.setCentralWidget(root)

    def _build_header(self):
        """Build the top bar with tabs, status pill, Import/Export, Start/Stop, and Emergency Stop."""
        bar = QFrame()
        bar.setObjectName("header")
        row = QHBoxLayout(bar)
        row.setContentsMargins(6, 4, 10, 1)
        row.setSpacing(8)
        row.addWidget(self.tab_bar, 0, Qt.AlignBottom)
        row.addStretch(1)

        # Status pill (hidden while in STANDBY with no refusal).
        self.phase_label = label()
        self.phase_label.setAlignment(Qt.AlignCenter)
        self.phase_label.setFixedHeight(28)
        self.phase_label.setMinimumWidth(150)
        self.phase_label.hide()
        row.addWidget(self.phase_label)

        # Phantom mode: red banner while active, toggle button always present.
        self.phantom_banner = label("PHANTOM MODE  ·  limits raised above the FDA ceilings  ·  not for people or animals", bold=True)
        self.phantom_banner.setAlignment(Qt.AlignCenter)
        self.phantom_banner.setFixedHeight(24)
        self.phantom_banner.setStyleSheet("background: #b91c1c; color: white;")
        self.phantom_banner.setToolTip("Limits raised above the FDA ceilings. For phantom or water-tank tests only: not for people or animals.")
        self.phantom_banner.hide()
        self.phantom_button = QPushButton("Phantom mode", clicked=self.toggle_phantom)
        self.phantom_button.setProperty("role", "ghost")
        self.phantom_button.setProperty("scale", "small")
        self.phantom_button.setFixedHeight(28)
        self.phantom_button.setToolTip(
            "Raises the MI / ISPPA / ISPTA ceilings for phantom or water-tank tests. Asks for the password.\n"
            "Click again to return to the FDA limits. Always starts in FDA mode.")
        row.addWidget(self.phantom_button)

        # Shot JSON Import / Export buttons.
        for text, slot, tip in (
            ("Import", self.import_shot, "Load shot parameters from a JSON file."),
            ("Export", self.export_shot, "Save the shot parameters to a JSON file."),
        ):
            button = QPushButton(text, clicked=slot)
            button.setToolTip(tip + "\nTransducer, single pulse, Tukey alpha, transducer voltage, derating and experiment.")
            button.setProperty("role", "ghost")
            button.setProperty("scale", "small")
            button.setFixedHeight(28)
            row.addWidget(button)
        row.addSpacing(6)

        # Emission controls: Start, Start with MRI trigger, Stop.
        start_btn = QPushButton("Start", clicked=self.start)
        start_btn.setProperty("role", "go")
        start_btn.setToolTip(
            "Shows the shot and its FDA values, then starts at once on confirmation.\n"
            "Refused if the transducer voltage exceeds the FDA max."
        )
        trigger_btn = QPushButton("Start with trigger", clicked=self.start_triggered)
        trigger_btn.setProperty("role", "go")
        trigger_btn.setToolTip(
            "Same confirmation, then waits for the next MRI TR edge on the Nucleo BNC input.\n"
            "Needs a live Safety board link. Stop cancels the wait."
        )
        stop_btn = QPushButton("Stop", clicked=self.disarm)
        stop_btn.setProperty("role", "danger")
        stop_btn.setToolTip(
            "Stops the console emission, or cancels a wait for the MRI TR.\n"
            "The safety board is not commanded: use EMERGENCY STOP for a hardware stop."
        )
        for button, width in ((start_btn, 76), (trigger_btn, 128), (stop_btn, 76)):
            button.setFixedSize(width, 28)
            row.addWidget(button)
        row.addSpacing(6)

        # Hardware emergency stop (always reachable via Esc).
        emergency_btn = QPushButton("EMERGENCY STOP", clicked=self.emergency)
        emergency_btn.setObjectName("emergency")
        emergency_btn.setFixedHeight(28)
        emergency_btn.setToolTip(
            "Esc. Stops at once: firmware STOP (resent until acknowledged), Out and CONFIG_VALID low,\n"
            "so CLEAR_N falls, the ARMED latch clears and the gate is blanked; the console emission stops too.\n"
            "Then asks for confirmation to latch the board in FAULT (ESTOP) until Clear faults."
        )
        row.addWidget(emergency_btn)
        self.escape_shortcut = QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self.emergency,
                                         context=Qt.WindowShortcut)
        return bar

    def _build_console_tab(self):
        """Build the main Console tab with left parameter cards, top pulse bar, and stacked plots."""
        page = QWidget()
        page.setObjectName("page")
        row = QHBoxLayout(page)
        row.setContentsMargins(10, 10, 10, 10)

        # Left column: Transducer, Experiment timing, FDA limits cards.
        self.transducer_card = TransducerCard(self.limits, self.on_input, self.log)
        self.experiment_card = ExperimentCard(self.on_input, self.log)
        self.limits_card = LimitsCard(self.limits, self.on_input, self.go_to_max)
        self.side = self._side_column([self.transducer_card, self.experiment_card, self.limits_card])

        # Right area: Single-pulse bar on top, pulse/experiment plots and log drawer below.
        self.pulse_bar = PulseBar(self.on_input)
        self.pulse_plot = PulsePlotCard()
        self.experiment_plot = ExperimentPlotCard(self._draw_experiment)

        graphs = QWidget()
        graphs.setObjectName("page")
        column = QVBoxLayout(graphs)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(10)
        column.addWidget(self.pulse_bar)

        self.graph_split = ProportionalSplitter()
        self.graph_split.setHandleWidth(10)
        for widget, weight in ((self.pulse_plot, 3), (self.experiment_plot, 2)):
            self.graph_split.addWidget(widget)
            self.graph_split.weights[widget] = weight
        self.graph_split.addWidget(self.log_dock.panel)
        self.graph_split.fixed[self.log_dock.panel] = self.log_dock.height
        for index in range(3):
            self.graph_split.setCollapsible(index, False)
        column.addWidget(self.graph_split, 1)

        self.console_split = QSplitter(Qt.Horizontal)
        self.console_split.setHandleWidth(10)
        self.console_split.addWidget(self.side)
        self.console_split.addWidget(graphs)
        self.console_split.setStretchFactor(0, 0)
        self.console_split.setStretchFactor(1, 1)
        self.console_split.setCollapsible(0, False)
        self.console_split.setCollapsible(1, False)
        self.console_split.setSizes([300, 1300])
        row.addWidget(self.console_split)
        return page

    @staticmethod
    def _side_column(cards):
        """Wrap the left parameter cards in a vertical scroll area so short screens stay usable."""
        inner = QWidget()
        inner.setObjectName("page")
        column = QVBoxLayout(inner)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(10)
        for frame in cards:
            column.addWidget(frame)
        column.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(inner.minimumSizeHint().width() + 10)
        return scroll

    def show_page(self, index):
        """Only let the active tab dictate minimum size so hidden tabs do not force scroll bars."""
        for number in range(self.tab_pages.count()):
            policy = QSizePolicy.Preferred if number == index else QSizePolicy.Ignored
            self.tab_pages.widget(number).setSizePolicy(policy, policy)
        self.tab_pages.setCurrentIndex(index)
        # Esc belongs to the MBN views (cancel a pick, close a dialog); the Emergency stop button stays there
        self.escape_shortcut.setEnabled(self.tab_pages.widget(index) is not self.mbn_panel)
        self.tab_pages.adjustSize()
        self.body.updateGeometry()

    # =========================================================================
    # 2. Log drawer delegation
    # =========================================================================

    def log(self, text):
        """Append a timestamped entry to the session log."""
        self.log_dock.append(text)

    def toggle_log(self):
        """Show or hide the collapsible session log drawer."""
        self.log_dock.toggle(self.tab_bar.currentIndex() == 0, self.graph_split, self.body)

    def place_log(self, *_):
        """Reparent the log drawer when switching between the Console tab and other tabs."""
        self.log_dock.place(self.tab_bar.currentIndex() == 0, self.graph_split, self.body)

    def _on_log_dragged(self, *_):
        """Remember the user-resized height of the log drawer."""
        self.log_dock.record_height()

    # =========================================================================
    # 3. Protocol assembly and real-time safety recomputation
    # =========================================================================

    def fit_side(self):
        """Grow the left column to fit the cards (never shrinks it), so a wider limits text is not clipped."""
        inner = self.side.widget()
        self.limits_card.layout().invalidate()
        inner.layout().invalidate()
        inner.layout().activate()
        width = max(inner.minimumSizeHint().width(), self.limits_card.minimumSizeHint().width()) + 24
        if width > self.side.minimumWidth():
            self.side.setMinimumWidth(width)
            sizes = self.console_split.sizes()
            if sizes and sizes[0] < width:
                self.console_split.setSizes([width, max(sizes[1] - (width - sizes[0]), 1)])

    def toggle_phantom(self):
        """Leave phantom mode at once, or enter it after the password."""
        if self.phantom:
            self.set_phantom(False)
            return
        if self.state.firing or self.state.waiting:
            QMessageBox.information(self, "Phantom mode", "Stop the current shot before changing the limits.")
            return
        text, ok = QInputDialog.getText(
            self, "Phantom mode",
            "Limits above the FDA ceilings, for phantom or water-tank tests only.\nPassword:",
            QLineEdit.Password)
        if not ok:
            return
        if text != PHANTOM_PASSWORD:
            self.log("Phantom mode refused: wrong password.")
            QMessageBox.warning(self, "Phantom mode", "Wrong password.")
            return
        self.set_phantom(True)

    def set_phantom(self, on):
        """Switch the whole console between the FDA limits and the phantom limits."""
        self.phantom = on
        self.evaluator = self.phantom_evaluator if on else self.fda_evaluator
        self.limits = self.evaluator.limits
        self.limits_card.set_limits(self.limits)
        self.fit_side()
        QTimer.singleShot(0, self.fit_side)
        self.pulse_plot.limit_name = self.limits.get("name", "FDA")
        self.phantom_banner.setVisible(on)
        self.phantom_button.setText("Back to FDA" if on else "Phantom mode")
        self.log("Phantom mode ON: MI/ISPPA/ISPTA ceilings raised. Not for people or animals." if on
                 else "Phantom mode OFF: FDA limits restored.")
        self.on_input()

    def margin(self):
        """Optional circuit safety margin below the FDA voltage ceiling (from fda_limits.json)."""
        return float(self.limits.get("circuit_margin_pct", 0))

    def protocol(self):
        """Build the current protocol dictionary from all parameter cards."""
        td = self.transducer_card.current()
        durations = self.experiment_card.durations()
        derate = self.limits_card.derate_box.isChecked() and td["focal_mm"]
        return {
            "f0_mhz": td["f0_mhz"] or 0.0,
            "drive_v": self.pulse_bar.drive.value(),
            "sensitivity_kpa_v": td["kpa_per_v"] or 0.0,
            "prf_hz": self.pulse_bar.prf.value(),
            "pulse_ms": self.pulse_bar.pulse.value(),
            "duration_s": durations["on_s"],
            "rest_s": durations["off_s"],
            "tr_s": self.experiment_card.tr.value(),
            "on_tr": round(self.experiment_card.on_tr.value()),
            "off_tr": round(self.experiment_card.off_tr.value()),
            "blocks": round(self.experiment_card.blocks.value()),
            "total_s": durations["total_s"],
            "margin_pct": self.margin(),
            "tukey": self.pulse_bar.tukey.value(),
            "depth_cm": td["focal_mm"] / 10 if derate else 0.0,
        }

    def board_scene(self):
        """Snapshot fed to the simulated STM32 safety board: phase, peak RF power into 50 ohm, duty, TR."""
        p = self.protocol()
        return {
            "phase": self.state.phase,
            "drive_w": p["drive_v"] ** 2 / 100,
            "duty": p["prf_hz"] * p["pulse_ms"] / 1000,
            "tr_s": self.experiment_card.tr.value(),
        }

    def on_input(self):
        """Cut any active shot/wait on parameter edits, then re-evaluate FDA limits and redraw."""
        self.state.refused = False
        if self.state.firing:
            self.cutoff("Protocol changed during emission")
        elif self.state.waiting:
            self.cancel_wait("Protocol changed while waiting for the MRI TR")
        elif self.state.phase in ("DONE", "CUT"):
            self.state.phase = "STANDBY"
            self.paint_status()
        self.recompute()

    def recompute(self):
        """Evaluate FDA safety metrics, highlight invalid inputs, and refresh readouts and plots."""
        protocol = self.protocol()
        result = self.evaluator.evaluate(protocol)
        self.result = result
        self.experiment_card.set_pulses(result["pulses"])
        self._paint_field_issues(protocol, result)
        self.limits_card.paint(result, self.transducer_card.current(), self.colors)
        self.pulse_plot.draw(protocol, result, self.pulse_bar.pulse, self.pulse_bar.off, self.colors)
        self._draw_experiment()
        self.paint_status()

    def _draw_experiment(self):
        """Redraw the whole-acquisition ON/OFF block timeline."""
        self.experiment_plot.draw(
            self.experiment_card.durations(),
            self.experiment_card.on_tr.value(),
            self.experiment_card.off_tr.value(),
            round(self.experiment_card.blocks.value()),
            self.colors,
        )

    def _paint_field_issues(self, protocol, result):
        """Highlight invalid input boxes in red and attach diagnostic messages to their tooltips."""
        issues = {}
        for box, key in (
            (self.pulse_bar.prf, "prf_hz"),
            (self.pulse_bar.pulse, "pulse_ms"),
            (self.experiment_card.tr, "tr_s"),
        ):
            if protocol[key] <= 0:
                issues[box] = "Must be positive."
        if not issues and result["duty"] > 1:
            issues[self.pulse_bar.pulse] = issues[self.pulse_bar.prf] = "The pulse is longer than the PRF period."
        if not result["errors"] and protocol["drive_v"] > result["v_threshold"]:
            issues[self.pulse_bar.drive] = f"Above {result['v_threshold']:.2f} V: a {self.limits.get('name', 'FDA')} limit is exceeded."
        self.pulse_bar.set_issues(issues)
        self.experiment_card.set_issues(issues)

    def go_to_max(self, key):
        """Set transducer drive voltage to the FDA ceiling for `key` (rounded down to 0.01 V)."""
        top = self.result["vmax"][key]
        if not self.result["errors"] and math.isfinite(top):
            self.pulse_bar.drive.setValue(math.floor(round(top * 100, 6)) / 100)

    # =========================================================================
    # 4. Emission state machine, MRI trigger wait, and emergency stop
    # =========================================================================

    def block_at(self, elapsed):
        """Return `(block_index, is_on, seconds_in_part)` at `elapsed` seconds into the session."""
        durations = self.experiment_card.durations()
        on, off = durations["on_s"], durations["off_s"]
        index = min(int(elapsed // (on + off)), round(self.experiment_card.blocks.value()) - 1)
        inside = elapsed - index * (on + off)
        return index, inside < on, inside if inside < on else inside - on

    def paint_status(self, elapsed=0.0):
        """Update the header status pill showing progress, waiting state, completion, or refusal."""
        c = self.colors
        durations = self.experiment_card.durations()
        total = durations["total_s"]
        blocks = round(self.experiment_card.blocks.value())
        pulses = self.result["pulses"] if self.result else 0
        tone = PHASE_TONES[self.state.phase]
        progress = None

        if self.state.phase == "WAITING":
            text = "Waiting for TR"
            tip = "Armed: the next MRI TR edge on the Nucleo BNC starts the shot.\nStop cancels the wait."
            last = self.board.tr_events[-1] if self.board.tr_events else None
            if last is not None:
                tip += f"\nLast TR seen: #{last['index']}"
                tip += f", interval {last['interval_us'] / 1000:.1f} ms." if last["interval_us"] else "."
        elif self.state.phase == "FIRING":
            index, emitting, inside = self.block_at(elapsed)
            text = f"{'Block' if emitting else 'Rest'} {index + 1}/{blocks}  {inside:.0f} s"
            if emitting:
                tip = f"Pulse {min(int(inside * self.pulse_bar.prf.value()) + 1, pulses)} / {pulses} of block {index + 1}."
            else:
                tip = f"Rest after block {index + 1}, {durations['off_s'] - inside:.0f} s left."
            tip += f"\nSession {elapsed:.0f} / {total:g} s."
            progress = min(elapsed / total, 1) if total else 1
            if not emitting:
                tone = "warn"
        elif self.state.phase == "DONE":
            text, tip = "Done", f"{total:g} s, {blocks} x {pulses} pulses."
        elif self.state.phase == "CUT":
            text, tip = "Cut", self.state.note
        elif self.state.refused:
            text, tip, tone = "Refused", self.state.note, "bad"
        else:
            self.phase_label.hide()
            return

        self.phase_label.show()
        self.phase_label.setText(text)
        self.phase_label.setToolTip(f"{tip}\nSimulated emission: no RF is sent to the amplifier.")
        fill = c[tone + "_bg"]
        if progress is not None:
            done = tint(c[tone + "_fg"], 0.25)
            fill = (
                f"qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {done}, stop:{progress:.3f} {done}, "
                f"stop:{min(progress + 0.001, 1):.3f} {c[tone + '_bg']}, stop:1 {c[tone + '_bg']})"
            )
        self.phase_label.setStyleSheet(
            f"background: {fill}; color: {c[tone + '_fg']}; border-radius: 14px; "
            f"border: 1px solid {tint(c[tone + '_fg'], 0.3)}; font-weight: bold"
        )

    def arm_block(self):
        """Return the blocking reason preventing emission, or an empty string if all interlocks pass."""
        r = self.result
        td = self.transducer_card.current()
        if not td["name"]:
            return f"No transducer: check {safety.TRANSDUCERS_DIR.name}/."
        if td["kpa_per_v"] is None:
            return f"{td['name']} has no pressure per volt: set kpa_per_v in {safety.TRANSDUCERS_DIR.name}/."
        if r["errors"]:
            return r["errors"][0]
        if not r["ok"]:
            return r["failures"][0]
        return self.board.arm_block()

    def start(self):
        """Open confirmation and start the simulated shot immediately."""
        self._begin_start(trigger=False)

    def start_triggered(self):
        """Open confirmation and arm the console to fire on the next MRI TR edge."""
        self._begin_start(trigger=True)

    def _begin_start(self, trigger):
        """Check safety interlocks, request operator confirmation, and enter WAITING or FIRING."""
        if self.state.firing or self.state.waiting:
            return
        reason = self.arm_block()
        if not reason and trigger:
            reason = self.board.trigger_ready()
        if reason:
            self.state.phase = "STANDBY"
            self.state.refused = True
            self.state.note = reason
            self.log(("Start with trigger" if trigger else "Start") + " refused: " + reason)
            self.paint_status()
            return
        if not shot_dialog.confirm(self, self.shot_view(), self.colors, trigger=trigger):
            self.log(("Start with trigger" if trigger else "Start") + " cancelled.")
            return
        self.state.refused = False
        self.state.outcome = ""
        if trigger:
            self.state.waiting = True
            self.state.wait_tr = self.board.last_tr_index()
            self.state.phase = "WAITING"
            self.log(
                f"Waiting for the next MRI TR on the Nucleo (last seen #{self.state.wait_tr}). "
                f"Shot: {self.pulse_bar.drive.value():.2f} V, TR {self.experiment_card.tr.value():g} s."
            )
            self.paint_status()
            return
        self.fire_shot("Started")

    def fire_shot(self, how):
        """Transition into FIRING and log the confirmed shot parameters."""
        self.state.waiting = False
        self.state.firing = True
        self.state.emitting = True
        self.state.t0 = time.monotonic()
        self.state.phase = "FIRING"
        durations = self.experiment_card.durations()
        self.log(
            f"{how} (simulated): {self.pulse_bar.drive.value():.2f} V, FDA max {self.result['v_threshold']:.2f} V, "
            f"{round(self.experiment_card.blocks.value())} x ({durations['on_s']:g} s ON + {durations['off_s']:g} s OFF), "
            f"TR {self.experiment_card.tr.value():g} s."
        )
        self.paint_status()

    def on_mri_trigger(self, tr_event):
        """Start firing when a new MRI TR trigger edge arrives from the Nucleo board."""
        if not self.state.waiting or tr_event["index"] <= self.state.wait_tr:
            return
        self.fire_shot(f"Triggered by MRI TR #{tr_event['index']}")

    def cancel_wait(self, why):
        """Abort waiting for an MRI TR edge and return to STANDBY."""
        self.state.waiting = False
        self.state.phase = "STANDBY"
        self.state.note = why
        self.log(why + ".")
        self.paint_status()

    def disarm(self):
        """Stop an active simulated shot or cancel an MRI TR wait."""
        if self.state.firing:
            self.cutoff("Stopped by the operator")
            return
        if self.state.waiting:
            self.cancel_wait("Wait for MRI TR cancelled by the operator")
            return
        self.state.phase = "STANDBY"
        self.state.refused = False
        self.paint_status()

    def emergency(self):
        """Immediately send firmware STOP and cut emission, then optionally latch ESTOP fault."""
        sent = self.board.emergency()
        if self.state.waiting:
            self.cancel_wait("Wait for MRI TR cancelled by emergency stop")
        if self.state.firing:
            self.cutoff("Emergency stop" + ("" if sent else " (safety board not connected)"))
        if self.state.confirming:
            return
        self.state.confirming = True
        try:
            if not sent:
                self.log("EMERGENCY STOP: safety board not connected, hardware stop NOT sent. Use the physical stop.")
                QMessageBox.warning(
                    self,
                    "Emergency stop",
                    "The console emission is stopped.\n\nThe safety board is NOT connected: no hardware stop was sent. "
                    "Use the physical stop if needed.",
                )
                return
            self.log("EMERGENCY STOP: emission stopped, STOP sent to the safety board.")
            box = QMessageBox(
                QMessageBox.Warning,
                "Emergency stop",
                "Emission stopped. The safety board received STOP: Out and CONFIG_VALID are low, CLEAR_N has dropped the arming.",
                parent=self,
            )
            box.setInformativeText(
                "Are you sure you want an emergency stop?\nThe board will stay in FAULT and refuse "
                "any configuration until Clear faults in the Safety board tab."
            )
            latch = box.addButton("Yes, emergency stop", QMessageBox.DestructiveRole)
            plain = box.addButton("No, plain stop", QMessageBox.RejectRole)
            latch.setProperty("role", "danger")
            plain.setProperty("role", "ghost")
            for button in (latch, plain):
                repolish(button)
            box.setDefaultButton(plain)
            box.setEscapeButton(plain)
            box.exec()
            if box.clickedButton() is latch:
                self.log("EMERGENCY STOP confirmed: ESTOP sent, the board latches in FAULT.")
                self.board.latch()
            else:
                self.log("Emergency stop not latched: plain STOP only, the board can be configured again.")
        finally:
            self.state.confirming = False

    def cutoff(self, why):
        """Immediately halt simulated emission and record the cut reason."""
        self.state.firing = False
        self.state.emitting = False
        self.state.phase = "CUT"
        self.state.note = why
        self.state.outcome = "Cut: " + why
        self.log("Emission cut: " + why)
        self.paint_status()

    def on_tick(self):
        """10 Hz monitor loop: checks interlocks while waiting/firing and advances block progress."""
        if self.state.waiting:
            reason = self.arm_block() or self.board.trigger_ready()
            if reason:
                self.cancel_wait("Wait for MRI TR aborted: " + reason)
            else:
                self.paint_status()
            return
        if not self.state.firing:
            return
        reason = self.arm_block()
        if reason:
            self.cutoff(reason)
            return
        elapsed = time.monotonic() - self.state.t0
        total = self.experiment_card.durations()["total_s"]
        if elapsed >= total:
            self.state.firing = False
            self.state.emitting = False
            self.state.phase = "DONE"
            self.state.outcome = "Completed within limits"
            blocks = round(self.experiment_card.blocks.value())
            self.log(f"Emission completed: {total:g} s, {blocks} x {self.result['pulses']} pulses.")
            self.paint_status()
            return
        index, emitting, _ = self.block_at(elapsed)
        if emitting != self.state.emitting:
            self.log(f"Block {index + 1} started." if emitting else f"Block {index + 1} done, rest.")
        self.state.emitting = emitting
        self.paint_status(elapsed)

    # =========================================================================
    # 5. Start confirmation view, shot JSON import/export, and session reports
    # =========================================================================

    def shot_view(self):
        """Build the summary dictionary rendered by ShotDialog before firing."""
        r = self.result
        td = self.transducer_card.current()
        durations = self.experiment_card.durations()
        c = self.colors
        lim = self.limits["limits"]
        derated = r["derating"] < 1
        alpha = self.limits.get("derating_db_cm_mhz", 0.3)
        blocks = round(self.experiment_card.blocks.value())
        unit = 60 if durations["total_s"] >= 120 else 1
        protocol = self.protocol()
        spec = signals.PulseEnvelope.plot_spec(protocol, r)

        fda = []
        for key in safety.KEYS:
            units = lim[key]["unit"].replace("cm2", "cm²")
            units = f" {units}" if units else ""
            name = lim[key]["label"] + (".3" if derated and key != "mi" else "")
            fda.append((
                name,
                f"{fmt(r[key])}{units}",
                safety.limit_text(lim[key]),
                None if lim[key]["max"] is None else r["ratio"][key],
                c["text"] if lim[key]["max"] is None else LimitsCard.level_color(r["ratio"][key], c),
            ))
        tightest = lim[r["binding"]]["label"]
        hw = self.limits.get("hardware")
        where = f"derated {alpha:g} dB/cm/MHz at {td['focal_mm']:g} mm" if derated else "in water, not derated"
        return {
            "transducer": (
                f"{td['name']}  ·  {td['f0_mhz']:g} MHz  ·  {td['kpa_per_v']:g} kPa/V"
                + ("" if td["measured"] else " (datasheet value)")
            ),
            "tiles": [
                ("Transducer voltage", f"{self.pulse_bar.drive.value():.2f} V", f"{self.limits.get('name', 'FDA')} max {r['v_threshold']:.2f} V", c["primary"]),
                ("Peak pressure", f"{r['pressure_mpa']:.3f} MPa", "in water", "#4338ca"),
                ("Acquisition", f"{self.experiment_card.acq.value():g} min", f"{blocks * durations['on_s']:g} s of sonication", "#0f766e"),
                ("Pulses", f"{r['pulses'] * blocks}", f"{r['pulses']} per block", "#b45309"),
            ],
            "voltage": self.pulse_bar.drive.value(),
            "pulse_curves": spec["curves"],
            "pulse_lines": spec["lines"],
            "pulse_range": spec["xrange"],
            "pulse": [
                ("PRF", self.pulse_bar.prf.text()),
                ("T<sub>RF</sub>", self.pulse_bar.pulse.text()),
                ("T<sub>gap</sub>", self.pulse_bar.off.text()),
                ("Duty cycle", f"{self.pulse_bar.duty.value():g} %"),
                ("Tukey α", f"{self.pulse_bar.tukey.value():g}"),
            ],
            "blocks": (durations["on_s"], durations["off_s"], blocks, unit),
            "experiment": [
                ("TR", f"{self.experiment_card.tr.value():g} s"),
                ("ON", f"{self.experiment_card.on_tr.value():g} TR  ·  {durations['on_s']:g} s"),
                ("OFF", f"{self.experiment_card.off_tr.value():g} TR  ·  {durations['off_s']:g} s"),
                ("Blocks", f"{blocks}"),
                ("Total", f"{durations['total_s'] / 60:g} min"),
            ],
            "fda": fda,
            "limits_title": f"{self.limits.get('name', 'FDA')} limits" + (" (above FDA)" if self.phantom else ""),
            "verdict": (
                f"PHANTOM MODE, not for people or animals  ·  hardware ceiling only: "
                f"{hw['max_peak_power_w']:g} W peak into {hw['load_ohm']:g} ohm = {r['v_threshold']:.0f} V"
                if self.phantom and hw else
                f"Within FDA limits, {where}  ·  tightest: {tightest} at {100 * r['ratio'][r['binding']]:.0f} %"
            ),
        }

    def shot_params(self):
        """Serialize current shot settings to a portable JSON dictionary."""
        td = self.transducer_card.current()
        return {
            "tfus_shot": 1,
            "transducer": td["name"],
            "prf_hz": self.pulse_bar.prf.value(),
            "pulse_ms": self.pulse_bar.pulse.value(),
            "tukey": self.pulse_bar.tukey.value(),
            "drive_v": self.pulse_bar.drive.value(),
            "derated": self.limits_card.derate_box.isChecked(),
            "tr_s": self.experiment_card.tr.value(),
            "on_tr": round(self.experiment_card.on_tr.value()),
            "off_tr": round(self.experiment_card.off_tr.value()),
            "blocks": round(self.experiment_card.blocks.value()),
        }

    def export_shot(self):
        """Prompt for a file path and save the current shot parameters as JSON."""
        try:
            SHOT_FOLDER.mkdir(exist_ok=True)
        except OSError:
            pass
        path = QFileDialog.getSaveFileName(
            self,
            "Export shot parameters",
            str(SHOT_FOLDER / f"shot_{datetime.now():%Y%m%d_%H%M%S}.json"),
            "Shot parameters (*.json)",
        )[0]
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(self.shot_params(), handle, indent=2)
        except OSError as error:
            self.log(f"Shot parameters not saved ({error}).")
            return
        self.log(f"Shot parameters exported to {path}")

    def import_shot(self):
        """Load and validate shot parameters from a JSON file into all parameter cards."""
        path = QFileDialog.getOpenFileName(
            self,
            "Import shot parameters",
            str(SHOT_FOLDER if SHOT_FOLDER.exists() else safety.ROOT),
            "Shot parameters (*.json)",
        )[0]
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
            values = {key: float(data[key]) for key in SHOT_KEYS}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            self.log(f"Import failed, {path} is not a shot file ({error}).")
            return

        pulse = timing.PulseTiming.solve(("prf_hz", values["prf_hz"]), ("on_ms", values["pulse_ms"]))
        session = timing.SessionSchedule.update(
            {"tr_s": values["tr_s"], "on_tr": values["on_tr"], "off_tr": values["off_tr"],
             "blocks": values["blocks"], "acq_min": 0},
            "blocks",
            "acq_min",
        )[0]
        if pulse is None or session is None or values["drive_v"] < 0:
            self.log(f"Import failed, inconsistent values in {path}.")
            return

        wanted = str(data.get("transducer", ""))
        if wanted and not self.transducer_card.select_by_name(wanted):
            self.log(
                f"Import: transducer {wanted} is not in {safety.TRANSDUCERS_DIR.name}/, "
                f"kept {self.transducer_card.current()['name']}."
            )
        try:
            alpha = min(max(float(data["tukey"]), 0.0), 1.0)
        except (KeyError, TypeError, ValueError):
            alpha = None

        self.pulse_bar.apply_values(pulse, values["drive_v"], alpha)
        self.experiment_card.apply_values(session)
        self.limits_card.derate_box.blockSignals(True)
        self.limits_card.derate_box.setChecked(bool(data.get("derated", False)))
        self.limits_card.derate_box.blockSignals(False)
        self.on_input()
        self.log(f"Shot parameters imported from {path}")

    def export_report(self):
        """Write a timestamped JSON session report (protocol, FDA result, MBN, log) to reports/."""
        now = datetime.now()
        file = REPORTS_FOLDER / f"session_{now:%Y%m%d_%H%M%S}.json"
        r = self.result
        payload = {
            "app": "python",
            "time": now.isoformat(timespec="seconds"),
            "phase": self.state.phase,
            "outcome": self.state.outcome,
            "phantom_mode": self.phantom,
            "limits": self.limits,
            "protocol": self.protocol(),
            "transducer": self.transducer_card.current(),
            "result": {key: value for key, value in r.items() if key not in ("errors", "failures")},
            "errors": r["errors"],
            "failures": r["failures"],
            "mbn": self.mbn_panel.result,
            "log": self.log_dock.lines,
        }
        try:
            REPORTS_FOLDER.mkdir(exist_ok=True)
            file.write_text(json.dumps(finite(payload), indent=2), encoding="utf-8")
        except OSError as error:
            self.log(f"Report not saved ({error}).")
            return
        self.log(f"Exported {file}")

    def open_reports(self):
        """Open the reports folder in the system file explorer."""
        try:
            REPORTS_FOLDER.mkdir(exist_ok=True)
        except OSError as error:
            self.log(f"Reports folder unavailable ({error}).")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(REPORTS_FOLDER)))

    # =========================================================================
    # 6. Theme application and clean shutdown
    # =========================================================================

    def apply_style(self):
        """Apply the Theme QSS stylesheet and propagate colors to every subpanel and plot."""
        self.setStyleSheet(self.theme.build_stylesheet())
        self.limits_card.apply_theme(self.colors)
        self.pulse_plot.apply_theme(self.colors)
        self.experiment_plot.apply_theme(self.colors)
        self.board.apply_theme(self.colors)
        self.calibration.apply_theme(self.colors)
        self.recompute()

    def closeEvent(self, event):
        """Stop timers and cleanly shut down the safety board link and the MBN views."""
        self.clock.stop()
        self.board.shutdown()
        self.mbn_panel.shutdown()
        super().closeEvent(event)


def main():
    """Launch the maximized tFUS safety console Qt application."""
    app = QApplication(sys.argv)
    app.setFont(font(9))
    window = Console()
    window.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
