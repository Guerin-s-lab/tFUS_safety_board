"""Start confirmation: key figures, pulse and experiment previews, FDA gauges."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QDialog, QFrame, QGridLayout, QHBoxLayout, QPushButton, QScrollArea, QVBoxLayout, QWidget
import numpy as np
import pyqtgraph as pg

from widgets import PARAMS, RED, Gauge, card, font, label, repolish, tint


def tile(caption, value, sub, accent):
    """Key figure: small caption, large value, muted line under it."""
    frame = QFrame()
    frame.setObjectName("tile")
    frame.setStyleSheet(f"QFrame#tile {{ background: {tint(accent, 0.08)}; border: 1px solid {tint(accent, 0.35)}; "
                        f"border-radius: 8px; }}")
    box = QVBoxLayout(frame)
    box.setContentsMargins(12, 8, 12, 8)
    box.setSpacing(0)
    top = label(caption.upper(), "muted", size=7.5)
    big = label(value, bold=True, size=15)
    big.setStyleSheet(f"color: {accent}")
    box.addWidget(top)
    box.addWidget(big)
    box.addWidget(label(sub, "muted", size=8))
    return frame


def preview(colors, height=96):
    """Small static plot without mouse interaction."""
    plot = pg.PlotWidget()
    plot.setBackground(colors["plot"])
    plot.setMouseEnabled(x=False, y=False)
    plot.setMenuEnabled(False)
    plot.hideButtons()
    plot.hideAxis("left")
    plot.setFixedHeight(height)
    axis = plot.getAxis("bottom")
    axis.setStyle(tickFont=font(7), tickTextOffset=2)
    axis.setPen(colors["muted"])
    axis.setTextPen(colors["muted"])
    axis.enableAutoSIPrefix(False)
    plot.getPlotItem().setContentsMargins(2, 2, 6, 0)
    return plot


def facts(rows):
    """Two-column grid of name / value pairs."""
    grid = QGridLayout()
    grid.setHorizontalSpacing(10)
    grid.setVerticalSpacing(2)
    for row, (name, value) in enumerate(rows):
        grid.addWidget(label(name, "muted"), row, 0)
        item = label(value, bold=True)
        item.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        grid.addWidget(item, row, 1)
    grid.setColumnStretch(0, 1)
    return grid


def section(title, tone):
    """Create a titled rounded card and return `(frame, inner_vbox)`."""
    frame = card(tone)
    box = QVBoxLayout(frame)
    box.setContentsMargins(14, 10, 14, 10)
    box.setSpacing(6)
    box.addWidget(label(title, "section"))
    return frame, box


class ShotDialog(QDialog):
    """Asks whether to fire the shot described by `shot`, built by Console.shot_view."""

    def __init__(self, parent, shot, colors):
        """Populate the confirmation modal with tiles, pulse/experiment previews, and FDA gauges."""
        super().__init__(parent)
        self.setWindowTitle("Start the shot")
        self.setObjectName("shot")
        self.setStyleSheet("QDialog#shot, QWidget#shotbody { background: #f7f5f2; }")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 14)
        outer.setSpacing(10)
        body = QWidget()
        body.setObjectName("shotbody")
        layout = QVBoxLayout(body)
        layout.setContentsMargins(16, 14, 16, 0)
        layout.setSpacing(10)
        title = "Arm for the next MRI TR?" if shot.get("trigger") else "Fire this shot?"
        layout.addWidget(label(title, bold=True, size=14))
        layout.addWidget(label(shot["transducer"], "muted"))
        if shot.get("trigger"):
            layout.addWidget(label("After confirmation, the console waits for the next TR edge on the Nucleo BNC input.",
                                   "muted"))

        tiles = QHBoxLayout()
        tiles.setSpacing(8)
        for caption, value, sub, accent in shot["tiles"]:
            tiles.addWidget(tile(caption, value, sub, accent), 1)
        layout.addLayout(tiles)

        middle = QHBoxLayout()
        middle.setSpacing(10)
        pulse, box = section("Single pulse", "blue")
        plot = preview(colors)
        for t, env in shot["pulse_curves"]:
            plot.plot(1000 * np.asarray(t), env, pen=pg.mkPen(colors["primary"], width=1.8))
        for level in shot["pulse_lines"]:
            plot.addLine(y=level, pen=pg.mkPen(RED, width=1, style=Qt.DashLine))
        reach = max([abs(level) for level in shot["pulse_lines"]] + [shot["voltage"], 1e-9])
        plot.setYRange(-1.15 * reach, 1.15 * reach, padding=0)
        plot.setXRange(*(1000 * value for value in shot["pulse_range"]), padding=0)
        box.addWidget(plot)
        box.addWidget(self.axis_note("Time (ms)"))
        box.addLayout(facts(shot["pulse"]))
        middle.addWidget(pulse, 1)

        experiment, box = section("Experiment", "teal")
        plot = preview(colors)
        on, off, blocks, unit = shot["blocks"]
        t, y = [0.0], [0.0]
        for k in range(blocks):
            start = k * (on + off) / unit
            t += [start, start, start + on / unit, start + on / unit]
            y += [0, 1, 1, 0]
        t.append(blocks * (on + off) / unit)
        y.append(0)
        fill = QColor(PARAMS["tr_on"])
        fill.setAlpha(110)
        plot.plot(t, y, pen=pg.mkPen(PARAMS["tr_on"], width=1.8), fillLevel=0, brush=fill)
        plot.setYRange(-0.1, 1.25, padding=0)
        plot.setXRange(0, t[-1] * 1.01, padding=0)
        box.addWidget(plot)
        box.addWidget(self.axis_note(f"Time ({'min' if unit == 60 else 's'})"))
        box.addLayout(facts(shot["experiment"]))
        middle.addWidget(experiment, 1)
        layout.addLayout(middle)

        limits, box = section(shot.get("limits_title", "FDA limits"), "amber")
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        for row, (name, value, limit, ratio, color) in enumerate(shot["fda"]):
            grid.addWidget(label(name, bold=True), row, 0)
            item = label(value, bold=True)
            item.setStyleSheet(f"color: {color}")
            item.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            grid.addWidget(item, row, 1)
            grid.addWidget(label(limit, "muted"), row, 2)
            gauge = Gauge()
            gauge.track = QColor(colors["track"])
            gauge.set_value(ratio or 0, color)
            grid.addWidget(gauge, row, 3, Qt.AlignVCenter)
            percent = label("" if ratio is None else f"{100 * ratio:.0f} %", "muted")
            percent.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            percent.setMinimumWidth(40)
            grid.addWidget(percent, row, 4)
        grid.setColumnStretch(3, 1)
        box.addLayout(grid)
        badge = label(shot["verdict"], bold=True)
        badge.setAlignment(Qt.AlignCenter)
        badge.setStyleSheet(f"background: {colors['ok_bg']}; color: {colors['ok_fg']}; border: 1px solid "
                            f"{tint(colors['ok_fg'], 0.3)}; border-radius: 12px; padding: 3px 10px;")
        box.addWidget(badge)
        layout.addWidget(limits)

        scroll = QScrollArea()
        scroll.setWidget(body)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        outer.addWidget(scroll, 1)
        bottom = QHBoxLayout()
        bottom.setContentsMargins(16, 0, 16, 0)
        bottom.addWidget(label("Simulated emission: no RF is sent to the amplifier.", "muted", size=8))
        bottom.addStretch(1)
        cancel = QPushButton("Cancel", clicked=self.reject)
        go = QPushButton("Arm for trigger" if shot.get("trigger") else "Start", clicked=self.accept)
        cancel.setProperty("role", "ghost")
        go.setProperty("role", "go")
        for button in (cancel, go):
            button.setFixedSize(130 if shot.get("trigger") else 96, 30)
            repolish(button)
            bottom.addWidget(button)
        cancel.setDefault(True)
        cancel.setFocus()
        outer.addLayout(bottom)
        room = (parent.screen() if parent else self.screen()).availableGeometry()
        hint = body.sizeHint()
        self.resize(min(860, room.width() - 40), min(hint.height() + 70, room.height() - 60))


    @staticmethod
    def axis_note(text):
        """Create a small centered axis caption placed under a preview plot."""
        note = label(text, "muted", size=7.5)
        note.setAlignment(Qt.AlignCenter)
        return note


def confirm(parent, shot, colors, trigger=False):
    """Show the modal confirmation dialog and return True if the operator accepted."""
    shot = dict(shot, trigger=trigger)
    return ShotDialog(parent, shot, colors).exec() == QDialog.Accepted
