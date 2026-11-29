"""Pytest configuration: add src/ to import path."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
