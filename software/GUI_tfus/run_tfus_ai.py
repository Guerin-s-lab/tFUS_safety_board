"""Starts the AI interface (MCP over stdio) from any folder: python run_tfus_ai.py [serve|list|call ...]"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tfus_ai.server import main  # noqa: E402

sys.exit(main(sys.argv[1:] or ["serve"]))
