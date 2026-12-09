"""Triangle surface helpers (ports of the Library functions and of the iso2mesh calls used by MBN).

Meshes are (vertices (n, 3) float, faces (m, 3) int, 0-based).
"""

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph


def face_centers(vertices, faces):
    """Centre of each triangle."""
    return vertices[faces].mean(axis=1)


def surface_normals(vertices, faces):
    """Unit normal of each triangle from its vertex order (iso2mesh surfacenorm)."""
    p = vertices[faces]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.where(length == 0, 1, length)


def isosurface(volume, level, x, y, z):
    """Marching cubes of a (ny, nx, nz) volume on axes x, y, z (MATLAB isosurface layout).

    Returns (vertices (n, 3) as [x y z], faces); empty arrays when the level is not crossed.
    """
    from skimage import measure

    lo, hi = float(np.min(volume)), float(np.max(volume))
    if not (lo < level < hi):
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    verts, faces, _, _ = measure.marching_cubes(np.asarray(volume, dtype=np.float32), level)
    # verts are in index units of (y, x, z); map them to metres by interpolating the axes
    ay = np.interp(verts[:, 0], np.arange(len(y)), y)
    ax = np.interp(verts[:, 1], np.arange(len(x)), x)
    az = np.interp(verts[:, 2], np.arange(len(z)), z)
    return np.column_stack([ax, ay, az]), faces.astype(np.int64)


def disconnected_parts(faces):
    """Split faces into connected components (faces sharing a vertex), as iso2mesh finddisconnsurf."""
    faces = np.asarray(faces)
    if faces.size == 0:
        return []
    n = faces.max() + 1
    rows = np.repeat(faces[:, 0], 2)
    edges = sparse.coo_matrix(
        (np.ones(faces.shape[0] * 2), (np.concatenate([faces[:, 0], faces[:, 0]]),
                                        np.concatenate([faces[:, 1], faces[:, 2]]))), shape=(n, n))
    count, labels = csgraph.connected_components(edges, directed=False)
    face_label = labels[faces[:, 0]]
    return [faces[face_label == k] for k in range(count) if np.any(face_label == k)]


def largest_part(faces):
    """Faces of the largest connected component."""
    parts = disconnected_parts(faces)
    return max(parts, key=len) if parts else faces


def remove_faces_at_vertices(faces, vertex_ids):
    """Drop every face that uses one of the vertices in `vertex_ids` (remove_faces_surf_mesh)."""
    if len(vertex_ids) == 0:
        return faces
    drop = np.isin(faces, np.asarray(vertex_ids)).any(axis=1)
    return faces[~drop]


def boundary_edges(faces):
    """Edges used by exactly one face (find_boundary_faces, second output), as (k, 2) vertex pairs."""
    f = np.asarray(faces)
    edges = np.concatenate([f[:, [0, 1]], f[:, [0, 2]], f[:, [1, 2]]])
    key = np.sort(edges, axis=1)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return edges[counts[inverse.ravel()] == 1]


def perimeters(edges):
    """Chain boundary edges into closed loops (perimeter_boundary_faces).

    Returns a list of (m, 2) arrays, each listing the edges of one loop in walking order.
    """
    remaining = [tuple(e) for e in np.asarray(edges)]
    loops = []
    while remaining:
        first = remaining.pop(0)
        loop = [first]
        current, end = first[1], first[0]
        while current != end:
            for index, (a, b) in enumerate(remaining):
                if a == current:
                    loop.append((a, b))
                    current = b
                    break
                if b == current:
                    loop.append((b, a))
                    current = a
                    break
            else:
                raise ValueError("Could not find valid next edge in perimeters().")
            remaining.pop(index)
        loops.append(np.asarray(loop))
    return loops


def smooth_faces(faces, vertices, values):
    """Average face values over faces sharing at least one vertex, weighted by 1/distance (smooth_faces)."""
    nf = len(faces)
    incidence = sparse.coo_matrix(
        (np.ones(nf * 3), (np.repeat(np.arange(nf), 3), faces.ravel())), shape=(nf, vertices.shape[0])).tocsr()
    incidence.data[:] = 1
    neighbours = (incidence @ incidence.T).tocoo()
    centers = face_centers(vertices, faces)
    i, j = neighbours.row, neighbours.col
    dist = np.linalg.norm(centers[i] - centers[j], axis=1)
    keep = dist > 0  # removes the face itself
    i, j, dist = i[keep], j[keep], dist[keep]
    weights = 1.0 / dist
    total = np.bincount(i, weights=weights, minlength=nf)
    mean = np.bincount(i, weights=values[j] * weights, minlength=nf)
    nb = np.divide(mean, total, out=np.zeros(nf), where=total > 0)
    return 0.5 * values + 0.5 * nb


def interp_face_to_vertex(faces, vertices, face_values):
    """Vertex values as the 1/distance weighted mean of the adjacent face values (interp_face2vert)."""
    nf = len(faces)
    centers = face_centers(vertices, faces)
    vid = faces.ravel()
    fid = np.repeat(np.arange(nf), 3)
    dist = np.linalg.norm(centers[fid] - vertices[vid], axis=1)
    weights = 1.0 / dist
    num = np.bincount(vid, weights=face_values[fid] * weights, minlength=len(vertices))
    den = np.bincount(vid, weights=weights, minlength=len(vertices))
    return np.divide(num, den, out=np.zeros(len(vertices)), where=den > 0)


def orient_outward(vertices, faces, reference):
    """Return faces wound so that surface_normals point away from `reference` for most triangles."""
    normals = surface_normals(vertices, faces)
    outward = np.mean(np.sum(normals * (face_centers(vertices, faces) - reference), axis=1) > 0)
    return faces if outward >= 0.5 else faces[:, ::-1].copy()


def cut_below_polyline(vertices, faces, polyline):
    """Remove faces below a polyline drawn in the (x, z) plane, keep the largest piece (remove_faces_belowLine).

    polyline: (k, 2) points as [x, z] in metres, k >= 2.
    """
    vx, vz = vertices[:, 0], vertices[:, 2]
    for p1, p2 in zip(polyline[:-1], polyline[1:]):
        if p2[0] == p1[0]:
            continue
        line_z = (vx - p1[0]) / (p2[0] - p1[0]) * (p2[1] - p1[1]) + p1[1]
        below = np.nonzero((vx >= min(p1[0], p2[0])) & (vx <= max(p1[0], p2[0])) & (vz < line_z))[0]
        faces = remove_faces_at_vertices(faces, below)
    return largest_part(faces)
