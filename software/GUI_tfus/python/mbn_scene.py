"""Qt widgets for the MBN views: interactive 3D scene, 2D polyline editor, bar chart.

Structure of this file:
1. `SceneWidget` — displays `mbn_core.render` output; drag to rotate, wheel to zoom, click to pick.
2. `PolylineCanvas` — draws the scalp mesh in the (x, z) plane and collects a polyline (precalc "Remove invalid faces").
3. `BarChart` — horizontal bars of the highest intensities.
"""

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from mbn_core.render import Camera, Mesh, render


# =============================================================================
# 1. 3D scene
# =============================================================================

class SceneWidget(QWidget):
    """Orthographic 3D view of `items` (meshes, lines, points) with MATLAB-style azimuth/elevation."""

    picked = Signal(object, int, object)  # item, face index, world point (np.ndarray)

    def __init__(self, parent=None):
        """Create an empty scene looking at azimuth 30, elevation 0."""
        super().__init__(parent)
        self.items = []
        self.camera = Camera(30, 0)
        self.rendered = None
        self.dirty = True
        self.fine = True
        self._press = None
        self._moved = False
        self._image = None
        self._extent = None
        self.setMinimumSize(200, 150)
        self.setMouseTracking(False)
        self.settle = QTimer(self, singleShot=True, interval=160, timeout=self._refine)

    # --- scene content -------------------------------------------------------------------------------------

    def set_items(self, items, fit=False):
        """Replace the scene content; optionally refit the camera on the first mesh."""
        self.items = list(items)
        if fit:
            self.fit()
        self.invalidate()

    def fit(self, points=None):
        """Centre and zoom on `points` (default: all mesh vertices)."""
        if points is None:
            chunks = [m.vertices for m in self.items if isinstance(m, Mesh) and len(m.vertices)]
            if not chunks:
                return
            points = np.vstack(chunks)
        self._extent = points
        self.camera.fit(points, max(self.width(), 1), max(self.height(), 1))
        self.invalidate()

    def set_view(self, az, el):
        """MATLAB view(az, el)."""
        self.camera.az, self.camera.el = float(az), float(el)
        self.invalidate()

    def invalidate(self, fine=True):
        """Request a redraw; `fine=False` uses the fast low-resolution pass (during drags)."""
        self.dirty = True
        self.fine = fine
        self.update()
        if not fine:
            self.settle.start()

    def _refine(self):
        """Redraw at full quality after interaction stops."""
        self.invalidate(True)

    def grab_image(self, width=1200, height=900):
        """Render the scene to a QImage at the requested size (used to save figures)."""
        cam = Camera(self.camera.az, self.camera.el, self.camera.scale * width / max(self.width(), 1),
                     self.camera.target)
        result = render(self.items, cam, width, height, ss=2)
        data = np.ascontiguousarray(result.image)
        return QImage(data.data, width, height, 3 * width, QImage.Format_RGB888).copy()

    # --- painting and interaction --------------------------------------------------------------------------

    def paintEvent(self, event):
        """Render if needed and blit the image."""
        painter = QPainter(self)
        w, h = self.width(), self.height()
        if self.dirty or self.rendered is None or (self.rendered.width, self.rendered.height) != (w, h):
            if self._extent is not None and self.rendered is not None and (self.rendered.width, self.rendered.height) != (w, h):
                self.camera.scale *= min(w, h) / max(min(self.rendered.width, self.rendered.height), 1)
            self.rendered = render(self.items, self.camera, w, h, ss=2 if self.fine else 1)
            img = np.ascontiguousarray(self.rendered.image)
            self._image = QImage(img.data, w, h, 3 * w, QImage.Format_RGB888).copy()
            self.dirty = False
        painter.drawImage(0, 0, self._image)

    def mousePressEvent(self, event):
        """Start a rotate/pan drag."""
        self._press = event.position()
        self._last = event.position()
        self._moved = False
        self._button = event.button()

    def mouseMoveEvent(self, event):
        """Rotate with the left button, pan with the right or middle button."""
        if self._press is None:
            return
        pos = event.position()
        dx, dy = pos.x() - self._last.x(), pos.y() - self._last.y()
        self._last = pos
        if abs(pos.x() - self._press.x()) + abs(pos.y() - self._press.y()) > 4:
            self._moved = True
        if not self._moved:
            return
        if self._button == Qt.LeftButton:
            self.camera.az -= dx * 0.4
            self.camera.el = float(np.clip(self.camera.el + dy * 0.4, -90, 90))
        else:
            right, up, _ = self.camera.basis()
            self.camera.target = self.camera.target - right * dx / self.camera.scale + up * dy / self.camera.scale
        self.invalidate(fine=False)

    def mouseReleaseEvent(self, event):
        """A click without movement picks the scalp-map face under the cursor."""
        if self._press is not None and not self._moved and event.button() == Qt.LeftButton and self.rendered:
            if self.fine and not self.dirty:
                hit = self.rendered.pick_at(event.position().x(), event.position().y())
            else:
                hit = None
            if hit is not None:
                self.picked.emit(hit[0], hit[1], hit[2])
        self._press = None

    def wheelEvent(self, event):
        """Zoom around the view centre."""
        self.camera.scale *= 1.0015 ** event.angleDelta().y()
        self.invalidate(fine=False)


# =============================================================================
# 2. Polyline editor
# =============================================================================

class PolylineCanvas(QWidget):
    """Scalp mesh seen along y; click to add polyline points, double-click to finish, Esc to cancel."""

    finished = Signal(object)  # (k, 2) array [x, z] in metres, or None when cancelled

    def __init__(self, parent=None):
        """Create an empty canvas."""
        super().__init__(parent)
        self.vertices = np.zeros((0, 3))
        self.faces = np.zeros((0, 3), int)
        self.points = []
        self.cursor = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(200, 150)

    def start(self, vertices, faces):
        """Show a mesh and begin a new polyline."""
        self.vertices, self.faces, self.points, self.cursor = vertices, faces, [], None
        self.setFocus()
        self.update()

    def _frame(self):
        """Scale and offset mapping metres (x, z) to pixels."""
        x, z = self.vertices[:, 0], self.vertices[:, 2]
        span = max(x.max() - x.min(), z.max() - z.min(), 1e-6)
        scale = 0.9 * min(self.width(), self.height()) / span
        return scale, (x.min() + x.max()) / 2, (z.min() + z.max()) / 2

    def to_pixel(self, px, pz):
        """Metres to pixels."""
        scale, cx, cz = self._frame()
        return QPointF(self.width() / 2 + (px - cx) * scale, self.height() / 2 - (pz - cz) * scale)

    def to_metres(self, point):
        """Pixels to metres."""
        scale, cx, cz = self._frame()
        return (point.x() - self.width() / 2) / scale + cx, -(point.y() - self.height() / 2) / scale + cz

    def paintEvent(self, event):
        """Draw the pancake mesh and the polyline so far."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("white"))
        if len(self.faces):
            painter.setPen(QPen(QColor(150, 170, 170), 0.5))
            painter.setBrush(QColor(230, 255, 252, 150))
            pts = [self.to_pixel(v[0], v[2]) for v in self.vertices]
            for tri in self.faces[:: max(1, len(self.faces) // 6000)]:
                painter.drawPolygon(QPolygonF([pts[i] for i in tri]))
        painter.setPen(QPen(QColor(220, 0, 0), 2))
        painter.setBrush(QColor(220, 0, 0))
        screen = [self.to_pixel(*p) for p in self.points]
        for a, b in zip(screen[:-1], screen[1:]):
            painter.drawLine(a, b)
        for point in screen:
            painter.drawEllipse(point, 3, 3)
        if screen and self.cursor is not None:
            painter.setPen(QPen(QColor(220, 0, 0), 1, Qt.DashLine))
            painter.drawLine(screen[-1], self.cursor)
        painter.setPen(QColor(60, 60, 60))
        painter.setFont(QFont("Segoe UI", 9))
        painter.drawText(10, 18, "Draw a polyline below which faces are not considered. "
                                 "Double-click when done, Esc to cancel.")

    def mouseMoveEvent(self, event):
        """Rubber-band segment."""
        self.cursor = event.position()
        self.update()

    def mousePressEvent(self, event):
        """Add a vertex."""
        if event.button() == Qt.LeftButton:
            self.points.append(self.to_metres(event.position()))
            self.update()

    def mouseDoubleClickEvent(self, event):
        """Finish the polyline (the double click already added its point on the first press)."""
        if len(self.points) >= 2:
            self.finished.emit(np.asarray(self.points, float))
        else:
            self.finished.emit(None)

    def keyPressEvent(self, event):
        """Escape cancels."""
        if event.key() == Qt.Key_Escape:
            self.finished.emit(None)


# =============================================================================
# 3. Bar chart
# =============================================================================

class BarChart(QWidget):
    """Horizontal bars of the highest values, the selected index highlighted, labels on the left."""

    def __init__(self, parent=None, top=5):
        """Create an empty chart that keeps the `top` highest values."""
        super().__init__(parent)
        self.top = top
        self.values = np.zeros(0)
        self.labels = []
        self.highlight = -1
        self.xlabel = "Intensity in nuclei [a.u.]"
        self.setMinimumHeight(120)

    def set_data(self, values, labels, highlight):
        """Keep the `top` highest values (descending) and mark `highlight`, an index into `values`."""
        values = np.asarray(values, float)
        labels = list(labels)
        order = [int(k) for k in np.argsort(-np.nan_to_num(values, nan=-np.inf))[: self.top]]
        self.values = values[order]
        self.labels = [labels[k] if k < len(labels) else "" for k in order]
        self.highlight = order.index(highlight) if highlight in order else -1
        self.update()

    def paintEvent(self, event):
        """Draw the bars, their labels and the value at the end of each bar."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("white"))
        n = len(self.values)
        if n == 0:
            return
        painter.setFont(QFont("Segoe UI", 9))
        metrics = painter.fontMetrics()
        left = max(metrics.horizontalAdvance(text) for text in self.labels) + 14
        right, top, bottom = 52, 8, 26
        plot = QRectF(left, top, self.width() - left - right, self.height() - top - bottom)
        ymax = float(np.nanmax(self.values)) if np.nanmax(self.values) > 0 else 1.0
        painter.setPen(QPen(QColor(60, 60, 60), 1))
        painter.drawLine(QPointF(plot.left(), plot.top()), QPointF(plot.left(), plot.bottom()))
        slot = plot.height() / n
        for k, value in enumerate(self.values):
            selected = k == self.highlight
            width = 0 if not np.isfinite(value) else value / ymax * plot.width()
            bar = QRectF(plot.left(), plot.top() + k * slot + slot * 0.15, width, slot * 0.7)
            painter.fillRect(bar, QColor(0, 255, 255) if selected else QColor(128, 128, 128))
            painter.setPen(QColor(0, 150, 170) if selected else QColor(0, 0, 0))
            painter.drawText(QRectF(0, bar.top(), plot.left() - 6, bar.height()), Qt.AlignRight | Qt.AlignVCenter,
                             self.labels[k])
            painter.drawText(QRectF(bar.right() + 4, bar.top(), right + 40, bar.height()), Qt.AlignLeft | Qt.AlignVCenter,
                             f"{value:.3g}")
        painter.setPen(QColor(0, 0, 0))
        painter.drawText(QRectF(plot.left(), plot.bottom() + 4, plot.width(), 20), Qt.AlignCenter, self.xlabel)
