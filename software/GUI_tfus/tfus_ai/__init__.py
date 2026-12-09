"""AI access to the tFUS console: every feature except firing.

    from tfus_ai import TfusApi
    api = TfusApi()
    api.evaluate_shot({...})

or, for an AI client, `python -m tfus_ai serve` (MCP over stdio) or `python -m tfus_ai call <tool> '{json}'`.
See README.md. The guard in guard.py makes firing impossible.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = ROOT / "python"
if str(PYTHON) not in sys.path:
    sys.path.insert(0, str(PYTHON))

from .api import TfusApi  # noqa: E402
from .guard import FiringForbidden  # noqa: E402

__all__ = ["TfusApi", "FiringForbidden", "ROOT"]
