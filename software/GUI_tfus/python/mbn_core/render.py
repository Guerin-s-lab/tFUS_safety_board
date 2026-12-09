"""Small software 3D renderer (orthographic, z-buffer, Gouraud colours, transparency, picking).

Used by the MBN planning view instead of MATLAB axes: no OpenGL driver or extra package is needed and the
output is deterministic (also testable without a display). Qt-free: `render` returns numpy images.
"""

from dataclasses import dataclass, field

import numba
import numpy as np

from .remesh import vertex_normals

# --- colour maps ---------------------------------------------------------------------------------------------

_PARULA = np.array([
    [0.2422, 0.1504, 0.6603], [0.2810, 0.3228, 0.9579], [0.1786, 0.5289, 0.9682], [0.0689, 0.6948, 0.8394],
    [0.2161, 0.7843, 0.5923], [0.6720, 0.7793, 0.2227], [0.9970, 0.7659, 0.2199], [0.9769, 0.9839, 0.0805]])


def parula(values):
    """Colours (n, 3) in [0, 1] of an approximation of MATLAB parula for values in [0, 1]."""
    t = np.clip(np.asarray(values, float), 0, 1) * (len(_PARULA) - 1)
    lo = np.minimum(t.astype(int), len(_PARULA) - 2)
    frac = (t - lo)[:, None]
    return _PARULA[lo] * (1 - frac) + _PARULA[lo + 1] * frac


# --- scene description ---------------------------------------------------------------------------------------

@dataclass
class Mesh:
    """Triangle mesh. `color` is (3,) or per-vertex (n, 3); `alpha` < 1 makes it translucent."""

    vertices: np.ndarray
    faces: np.ndarray
    color: np.ndarray = field(default_factory=lambda: np.array([0.8, 0.8, 0.8]))
    alpha: float = 1.0
    visible: bool = True
    pickable: bool = False
    shaded: bool = True
    wire: bool = False
    _normals: np.ndarray = None

    def normals(self):
        """Cached vertex normals."""
        if self._normals is None:
            self._normals = vertex_normals(self.vertices, self.faces) if len(self.faces) else np.zeros((0, 3))
        return self._normals


@dataclass
class Lines:
    """Line segments (k, 2, 3) drawn with a depth test."""

    segments: np.ndarray
    color: tuple = (0, 0, 0)
    width: float = 2.0
    visible: bool = True


@dataclass
class Points:
    """Round markers (k, 3)."""

    points: np.ndarray
    color: tuple = (0, 0, 0)
    size: float = 8.0
    visible: bool = True


@dataclass
class Camera:
    """Orthographic camera with MATLAB `view(az, el)` angles; `scale` is pixels per metre."""

    az: float = 30.0
    el: float = 0.0
    scale: float = 3000.0
    target: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def basis(self):
        """(right, up, toward-camera) unit vectors in world coordinates."""
        az, el = np.radians(self.az), np.radians(self.el)
        toward = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
        right = np.array([np.cos(az), np.sin(az), 0.0])
        up = np.cross(right, -toward)
        return right, up, toward

    def project(self, points, width, height):
        """Screen x, y (pixels, y down) and depth (larger = closer) of world points."""
        right, up, toward = self.basis()
        rel = points - self.target
        return (width / 2 + (rel @ right) * self.scale, height / 2 - (rel @ up) * self.scale, rel @ toward)

    def unproject(self, x, y, depth, width, height):
        """World point under screen pixel (x, y) at the given depth."""
        right, up, toward = self.basis()
        return (self.target + right * ((x - width / 2) / self.scale) + up * ((height / 2 - y) / self.scale)
                + toward * depth)

    def fit(self, points, width, height, margin=0.92):
        """Centre on the bounding box of `points` and zoom to fit."""
        lo, hi = points.min(axis=0), points.max(axis=0)
        self.target = (lo + hi) / 2
        radius = np.linalg.norm(hi - lo) / 2
        self.scale = margin * min(width, height) / (2 * max(radius, 1e-6))


# --- rasteriser kernels --------------------------------------------------------------------------------------

@numba.njit(cache=True)
def _fill(sx, sy, sz, faces, rgb, alpha, face_id, img, zbuf, pick, opaque):
    """Rasterise triangles with Gouraud colours; opaque ones write depth, translucent ones blend."""
    height, width = zbuf.shape
    for t in range(faces.shape[0]):
        i0, i1, i2 = faces[t, 0], faces[t, 1], faces[t, 2]
        x0, y0, z0 = sx[i0], sy[i0], sz[i0]
        x1, y1, z1 = sx[i1], sy[i1], sz[i1]
        x2, y2, z2 = sx[i2], sy[i2], sz[i2]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-12:
            continue
        xmin = max(int(np.floor(min(x0, x1, x2))), 0)
        xmax = min(int(np.ceil(max(x0, x1, x2))), width - 1)
        ymin = max(int(np.floor(min(y0, y1, y2))), 0)
        ymax = min(int(np.ceil(max(y0, y1, y2))), height - 1)
        for y in range(ymin, ymax + 1):
            py = y + 0.5
            for x in range(xmin, xmax + 1):
                px = x + 0.5
                w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) / area
                w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) / area
                w2 = 1.0 - w0 - w1
                if w0 < -1e-6 or w1 < -1e-6 or w2 < -1e-6:
                    continue
                z = w0 * z0 + w1 * z1 + w2 * z2
                if z <= zbuf[y, x]:
                    continue
                if opaque:
                    for c in range(3):
                        img[y, x, c] = w0 * rgb[i0, c] + w1 * rgb[i1, c] + w2 * rgb[i2, c]
                    zbuf[y, x] = z
                    pick[y, x] = face_id[t]
                else:
                    a = w0 * alpha[i0] + w1 * alpha[i1] + w2 * alpha[i2]
                    for c in range(3):
                        col = w0 * rgb[i0, c] + w1 * rgb[i1, c] + w2 * rgb[i2, c]
                        img[y, x, c] = img[y, x, c] * (1 - a) + col * a


@numba.njit(cache=True)
def _lines(sx0, sy0, sz0, sx1, sy1, sz1, color, radius, bias, img, zbuf):
    """Draw segments as discs stepped every pixel, hidden by closer surfaces."""
    height, width = zbuf.shape
    for k in range(sx0.shape[0]):
        dx, dy = sx1[k] - sx0[k], sy1[k] - sy0[k]
        steps = int(max(abs(dx), abs(dy))) + 1
        for s in range(steps + 1):
            t = s / steps
            cx, cy = sx0[k] + dx * t, sy0[k] + dy * t
            z = sz0[k] + (sz1[k] - sz0[k]) * t + bias
            for yy in range(int(cy - radius), int(cy + radius) + 1):
                for xx in range(int(cx - radius), int(cx + radius) + 1):
                    if xx < 0 or yy < 0 or xx >= width or yy >= height:
                        continue
                    if (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 > radius * radius:
                        continue
                    if z >= zbuf[yy, xx]:
                        for c in range(3):
                            img[yy, xx, c] = color[c]


@dataclass
class Rendered:
    """Result of `render`: final image, supersampled depth and pick buffers, and the pick decoder."""

    image: np.ndarray
    zbuf: np.ndarray
    pick: np.ndarray
    ss: int
    pick_items: list
    pick_offsets: np.ndarray
    camera: Camera
    width: int
    height: int

    def pick_at(self, x, y):
        """(item, face index, 3D point) under window pixel (x, y), or None when nothing pickable is there."""
        px, py = int(x * self.ss), int(y * self.ss)
        if not (0 <= py < self.pick.shape[0] and 0 <= px < self.pick.shape[1]):
            return None
        code = int(self.pick[py, px])
        if code < 0:
            return None
        k = int(np.searchsorted(self.pick_offsets, code, side="right")) - 1
        point = self.camera.unproject(px + 0.5, py + 0.5, float(self.zbuf[py, px]),
                                      self.width * self.ss, self.height * self.ss)
        return self.pick_items[k], code - int(self.pick_offsets[k]), point


def _shade(mesh, toward):
    """Per-vertex colour with a head-light (two-sided Lambert)."""
    n = len(mesh.vertices)
    color = np.broadcast_to(np.asarray(mesh.color, float), (n, 3)).astype(np.float32)
    if mesh.shaded:
        light = 0.45 + 0.55 * np.abs(mesh.normals() @ toward)
        color = color * light[:, None].astype(np.float32)
    return np.clip(color, 0, 1)


def render(items, camera, width, height, ss=2, background=(1.0, 1.0, 1.0)):
    """Draw the visible items; returns a `Rendered` with an (height, width, 3) uint8 image."""
    w, h = width * ss, height * ss
    cam = Camera(camera.az, camera.el, camera.scale * ss, camera.target)
    img = np.empty((h, w, 3), dtype=np.float32)
    img[:] = np.asarray(background, np.float32)
    zbuf = np.full((h, w), -np.inf, dtype=np.float32)
    pick = np.full((h, w), -1, dtype=np.int32)
    _, _, toward = cam.basis()

    prepared, offsets, pick_items, count = [], [], [], 0
    for item in items:
        if not isinstance(item, Mesh) or not item.visible or len(item.faces) == 0:
            continue
        sx, sy, sz = cam.project(item.vertices, w, h)
        entry = (item, sx.astype(np.float32), sy.astype(np.float32), sz.astype(np.float32),
                 item.faces.astype(np.int32), _shade(item, toward))
        prepared.append(entry)
        if item.pickable:
            offsets.append(count)
            pick_items.append(item)
            count += len(item.faces)

    pick_index = {id(item): k for k, item in enumerate(pick_items)}
    translucent = []
    for item, sx, sy, sz, faces, rgb in prepared:
        if item.alpha >= 1.0:
            ids = (offsets[pick_index[id(item)]] + np.arange(len(faces), dtype=np.int32)) if item.pickable \
                else np.full(len(faces), -1, np.int32)
            _fill(sx, sy, sz, faces, rgb, np.ones(len(sx), np.float32), ids, img, zbuf, pick, True)
        else:
            translucent.append((item, sx, sy, sz, faces, rgb))
    # translucent surfaces: far to near, each blended over what is behind (occluded by opaque surfaces)
    batch = []
    for item, sx, sy, sz, faces, rgb in translucent:
        depth = sz[faces].mean(axis=1)
        batch.append((depth, item, sx, sy, sz, faces, rgb))
    if batch:
        order = sorted(range(len(batch)), key=lambda k: float(np.mean(batch[k][0])))
        for k in order:
            depth, item, sx, sy, sz, faces, rgb = batch[k]
            seq = np.argsort(depth, kind="stable")
            alpha = np.full(len(sx), item.alpha, np.float32)
            _fill(sx, sy, sz, faces[seq], rgb, alpha, np.full(len(seq), -1, np.int32), img, zbuf, pick, False)

    for item in items:
        if isinstance(item, Lines) and item.visible and len(item.segments):
            seg = np.asarray(item.segments, float).reshape(-1, 2, 3)
            x0, y0, z0 = cam.project(seg[:, 0], w, h)
            x1, y1, z1 = cam.project(seg[:, 1], w, h)
            _lines(x0, y0, z0, x1, y1, z1, np.asarray(item.color, np.float32), item.width * ss / 2, 0.002, img, zbuf)
        elif isinstance(item, Points) and item.visible and len(item.points):
            pts = np.asarray(item.points, float).reshape(-1, 3)
            x0, y0, z0 = cam.project(pts, w, h)
            _lines(x0, y0, z0, x0, y0, z0, np.asarray(item.color, np.float32), item.size * ss / 2, 0.002, img, zbuf)

    final = img.reshape(height, ss, width, ss, 3).mean(axis=(1, 3)) if ss > 1 else img
    return Rendered(np.clip(final * 255 + 0.5, 0, 255).astype(np.uint8), zbuf, pick, ss, pick_items,
                    np.asarray(offsets, dtype=np.int64), cam, width, height)
