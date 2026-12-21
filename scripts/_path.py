"""
Add ``src/`` to ``sys.path``.

Every script in ``scripts/`` imports this module before any module of the
project::

    import _path  # noqa: F401
    from runner import FeatureImportanceGrouped

It also exposes ``ROOT`` (the repository root) and ``SRC``.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")

if SRC not in sys.path:
    sys.path.insert(0, SRC)
