"""Surface remesher (port of Library/Remesher with the corrections of 4_MBN/shims).

Same algorithm as the MATLAB version: subdivide long edges, then repeat (collapse short edges, merge badly shaped
triangles, subdivide long edges). Edges are processed in vertex-disjoint batches. The `project` step of the original
divides the displacement by the squared 2-norm of the normal matrix, which makes it nearly a no-op; this is kept.
"""

import numpy as np
from scipy.spatial import cKDTree

from .surface import surface_normals


def _first_mask(keys):
    """Boolean mask of the first occurrence of each value in `keys` (MATLAB unique(..., 'stable'))."""
    _, index = np.unique(keys, return_index=True)
    mask = np.zeros(len(keys), dtype=bool)
    mask[index] = True
    return mask


def _unique_rows_first(a, b, n):
    """Mask of the first occurrence of each (a, b) pair."""
    return _first_mask(a.astype(np.int64) * n + b)


def clean_patch(v, f):
    """Merge duplicate vertices, drop degenerate faces and unused vertices (cleanpatch)."""
    v, inverse = np.unique(v, axis=0, return_inverse=True)
    f = inverse.ravel()[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 0] != f[:, 2]) & (f[:, 1] != f[:, 2])]
    used = np.zeros(len(v), dtype=bool)
    used[f.ravel()] = True
    remap = np.cumsum(used) - 1
    return v[used], remap[f]


def vertex_normals(v, f):
    """Angle-weighted unit vertex normals."""
    p = v[f]
    normals = np.zeros_like(v)
    face_n = surface_normals(v, f)
    for k in range(3):
        a = p[:, (k + 1) % 3] - p[:, k]
        b = p[:, (k + 2) % 3] - p[:, k]
        cos = np.einsum("ij,ij->i", a, b) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-30)
        angle = np.arccos(np.clip(cos, -1, 1))
        np.add.at(normals, f[:, k], face_n * angle[:, None])
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.where(length == 0, 1, length)


class Projector:
    """Nearest-vertex displacement toward the reference surface (project.m)."""

    def __init__(self, v_ref):
        """Index the reference vertices."""
        self.v_ref = v_ref
        self.tree = cKDTree(v_ref)

    def __call__(self, v, f):
        """Return the projected vertices."""
        normals = vertex_normals(v, f)
        _, idx = self.tree.query(v)
        step = self.v_ref[idx] - v
        norm2 = np.linalg.norm(normals, 2) ** 2  # matrix 2-norm, as in the MATLAB code
        coef = np.sum(step * normals, axis=1) / norm2
        return v + coef[:, None] * normals


def _edge_lengths(v, f):
    """Lengths of the edges (0-1, 0-2, 1-2) of each face."""
    return (np.linalg.norm(v[f[:, 0]] - v[f[:, 1]], axis=1),
            np.linalg.norm(v[f[:, 0]] - v[f[:, 2]], axis=1),
            np.linalg.norm(v[f[:, 1]] - v[f[:, 2]], axis=1))


def _collapse_selection(a, b, face, order_key):
    """Pick vertex-disjoint edges, one per face, shortest/worst first (the unique/sortrows chain)."""
    order = np.argsort(order_key, kind="stable")
    a, b, face = a[order], b[order], face[order]
    keep = _first_mask(a)
    a, b, face = a[keep], b[keep], face[keep]
    keep = _first_mask(b)
    a, b, face = a[keep], b[keep], face[keep]
    keep = _first_mask(face)
    a, b = a[keep], b[keep]
    seq = np.empty(2 * len(a), dtype=a.dtype)
    seq[0::2], seq[1::2] = a, b
    kept = _first_mask(seq)
    both = kept[0::2] & kept[1::2]
    return a[both], b[both]


def edge_collapse(v, f, size, project):
    """Collapse edges shorter than size/sqrt(3) to their midpoint until none is left (edgecollaps)."""
    v, f = clean_patch(v, f)
    size = size / np.sqrt(3)
    while True:
        e1, e2, e3 = _edge_lengths(v, f)
        nf = len(f)
        lens = np.concatenate([e1, e2, e3])
        a = np.concatenate([f[:, 0], f[:, 0], f[:, 1]])
        b = np.concatenate([f[:, 1], f[:, 2], f[:, 2]])
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        face = np.tile(np.arange(nf), 3)
        short = lens < size
        if not short.any():
            break
        ca, cb = _collapse_selection(lo[short], hi[short], face[short], lens[short])
        if len(ca) == 0:
            break
        mid = (v[ca] + v[cb]) * 0.5
        v = v.copy()
        v[ca] = mid
        v[cb] = mid
        v, f = clean_patch(v, f)
        v = project(v, f)
    return v, f


def subdivide_large(v, f, flag, project):
    """Split edges longer than `flag` (or mean + 1.96 std when flag == 0) at their midpoint (subdividelarge)."""
    if flag == 0:
        e1, e2, e3 = _edge_lengths(v, f)
        allv = np.concatenate([e1, e2, e3])
        limit = allv.mean() + 1.96 * allv.std(ddof=1)
    else:
        limit = flag
    while True:
        e1, e2, e3 = _edge_lengths(v, f)
        nf = len(f)
        lens = np.concatenate([e1, e2, e3])
        a = np.concatenate([f[:, 0], f[:, 0], f[:, 1]])
        b = np.concatenate([f[:, 1], f[:, 2], f[:, 2]])
        opp = np.concatenate([f[:, 2], f[:, 1], f[:, 0]])
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        face = np.tile(np.arange(nf), 3)
        long_ = lens > limit
        if not long_.any():
            break
        lens, lo, hi, opp, face = lens[long_], lo[long_], hi[long_], opp[long_], face[long_]
        order = np.argsort(-lens, kind="stable")
        lens, lo, hi, opp, face = lens[order], lo[order], hi[order], opp[order], face[order]
        n = len(v)
        first = _unique_rows_first(lo, hi, n)
        s = np.nonzero(first)[0]       # first occurrence of every edge
        d = np.nonzero(~first)[0]      # second occurrences (edge shared by two faces)
        s_key = lo[s].astype(np.int64) * n + hi[s]
        if len(d) == 0:
            break
        d_key = lo[d].astype(np.int64) * n + hi[d]
        d_sorted = np.argsort(d_key, kind="stable")
        pos = np.searchsorted(d_key[d_sorted], s_key)
        pos = np.clip(pos, 0, len(d) - 1)
        match = d_key[d_sorted][pos] == s_key
        si = s[match]
        di = d[d_sorted[pos[match]]]
        if len(si) == 0:
            break
        # order by edge length (descending), keep faces used once
        order = np.argsort(-lens[si], kind="stable")
        si, di = si[order], di[order]
        seq = np.empty(2 * len(si), dtype=np.int64)
        seq[0::2], seq[1::2] = face[si], face[di]
        kept = _first_mask(seq)
        both = kept[0::2] & kept[1::2]
        si, di = si[both], di[both]
        if len(si) == 0:
            break
        va, vb = lo[si], hi[si]
        new_vertices = (v[va] + v[vb]) * 0.5
        new_ids = len(v) + np.arange(len(si))
        rows_face = np.concatenate([face[si], face[di]])
        rows_a = np.concatenate([lo[si], lo[di]])
        rows_b = np.concatenate([hi[si], hi[di]])
        rows_opp = np.concatenate([opp[si], opp[di]])
        rows_new = np.concatenate([new_ids, new_ids])
        old = v[f[rows_face]]
        n_old = np.cross(old[:, 0] - old[:, 1], old[:, 0] - old[:, 2])
        n_old /= np.maximum(np.linalg.norm(n_old, axis=1, keepdims=True), 1e-30)
        n_old = np.concatenate([n_old, n_old])
        v = np.vstack([v, new_vertices])
        f1 = np.column_stack([rows_a, rows_new, rows_opp])
        f2 = np.column_stack([rows_b, rows_new, rows_opp])
        new_f = np.vstack([f1, f2])
        p = v[new_f]
        n_new = np.cross(p[:, 0] - p[:, 1], p[:, 0] - p[:, 2])
        n_new /= np.maximum(np.linalg.norm(n_new, axis=1, keepdims=True), 1e-30)
        flipped = np.linalg.norm(n_new - n_old, axis=1) > 1
        new_f[flipped] = new_f[flipped][:, [0, 2, 1]]
        keep_face = np.ones(len(f), dtype=bool)
        keep_face[rows_face] = False
        f = np.vstack([f[keep_face], new_f])
        v = project(v, f)
    return v, f


def remove_bad_triangles(v, f, project):
    """Collapse the shortest edge of poorly shaped triangles (removebadtriangles)."""
    def quality(vv, ff):
        e1, e2, e3 = _edge_lengths(vv, ff)
        s = (e1 + e2 + e3) * 0.5
        area = np.sqrt(np.maximum(s * (s - e1) * (s - e2) * (s - e3), 0))
        longest = np.maximum(np.maximum(e1, e2), e3)
        return area / longest, (e1, e2, e3)

    q0, _ = quality(v, f)
    limit = q0.mean() - 1.65 * q0.std(ddof=1)
    while True:
        q, (e1, e2, e3) = quality(v, f)
        nf = len(f)
        shortest = np.argmin(np.column_stack([e1, e2, e3]), axis=1)
        a = np.where(shortest == 0, f[:, 0], np.where(shortest == 1, f[:, 0], f[:, 1]))
        b = np.where(shortest == 0, f[:, 1], np.where(shortest == 1, f[:, 2], f[:, 2]))
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        bad = q < limit
        if not bad.any():
            break
        ca, cb = _collapse_selection(lo[bad], hi[bad], np.arange(nf)[bad], q[bad])
        if len(ca) == 0:
            break
        mid = (v[ca] + v[cb]) * 0.5
        v = v.copy()
        v[ca] = mid
        v[cb] = mid
        v, f = clean_patch(v, f)
        v = project(v, f)
    return v, f


def remesh(vertices, faces, edge_length, iterations, log=None):
    """Remesh a triangle surface to a target edge length; returns (vertices, faces) with 0-based faces."""
    v, f = clean_patch(np.asarray(vertices, float), np.asarray(faces, np.int64))
    v, f = subdivide_large(v, f, edge_length, Projector(v))
    project = Projector(v)
    for step in range(iterations):
        v, f = edge_collapse(v, f, edge_length, project)
        v, f = remove_bad_triangles(v, f, project)
        v, f = subdivide_large(v, f, 0, project)
        v, f = remove_bad_triangles(v, f, project)
        if log is not None:
            log(f"Iteration {step + 1}: {len(f)} triangles, {len(v)} vertices.")
    return v, f
