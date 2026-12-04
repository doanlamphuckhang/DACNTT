"""Pytest path bootstrap so `pytest tests/` works standalone without manual PYTHONPATH."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT / "src", ROOT, ROOT / "tests"):
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)
