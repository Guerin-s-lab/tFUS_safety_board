"""Small helpers: make results JSON-safe and resolve paths."""

import math
from pathlib import Path

import numpy as np


def jsonable(value):
    """Convert numpy values, paths, NaN and infinity into plain JSON values (NaN and inf become null)."""
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, Path):
        return str(value)
    return value


def inside(path, folder):
    """Resolve `path` against `folder` and refuse anything that leaves it."""
    folder = Path(folder).resolve()
    target = (folder / path).resolve()
    if folder != target and folder not in target.parents:
        raise ValueError(f"{path!r} is outside {folder.name}/")
    return target
