"""CLI pipeline stages for the quant trading system.

Each submodule defines the command implementations that ``main`` wires to
argparse. Importing this package exposes ``BASE_DIR`` (the repository root)
so stage modules resolve the ``data/`` and ``models/`` directories relative to
the project, not to this ``cli/`` directory.
"""

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
