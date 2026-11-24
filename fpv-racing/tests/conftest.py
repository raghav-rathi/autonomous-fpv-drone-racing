"""Make `fpv` (the project root) and the test helpers importable: `python -m pytest tests -q` from the project root."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
