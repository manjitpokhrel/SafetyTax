"""Centralized configuration for SafetyTax.

All paths are resolved relative to the project root and can be overridden
via environment variables so the project is machine-agnostic.

Environment variables:
    SAFETYTAX_ROOT      Project root directory (default: auto-detected from
                        this file's location).
    SAFETYTAX_HF_HOME   HuggingFace cache root (default: ~/.hf_cache).
    SAFETYTAX_MODEL_ID  Model identifier on HuggingFace Hub
                        (default: Qwen/Qwen2.5-7B-Instruct).
    SAFETYTAX_DATA_DIR  Directory containing prompt datasets.
    SAFETYTAX_RESULTS_DIR Directory for generated experiment outputs.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------------
# This file lives at <root>/src/safetytax/config.py.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(os.environ.get("SAFETYTAX_ROOT", _PROJECT_ROOT))

# ---------------------------------------------------------------------------
# HuggingFace / model configuration
# ---------------------------------------------------------------------------
HF_HOME = Path(os.environ.get("SAFETYTAX_HF_HOME", Path.home() / ".hf_cache"))
TRANSFORMERS_CACHE = HF_HOME / "hub"
MODEL_ID = os.environ.get("SAFETYTAX_MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")

# ---------------------------------------------------------------------------
# Data / results directories
# ---------------------------------------------------------------------------
DATA_DIR = Path(
    os.environ.get("SAFETYTAX_DATA_DIR", PROJECT_ROOT / "data")
)
PROMPTS_DIR = DATA_DIR / "prompts"
RESULTS_DIR = Path(
    os.environ.get("SAFETYTAX_RESULTS_DIR", PROJECT_ROOT / "results")
)


def get_results_dir(phase: str | None = None) -> Path:
    """Return the results directory, optionally for a given phase."""
    if phase:
        return RESULTS_DIR / phase
    return RESULTS_DIR


def get_cache_dir() -> Path:
    """Return the HuggingFace cache directory."""
    return HF_HOME


__all__ = [
    "PROJECT_ROOT",
    "MODEL_ID",
    "HF_HOME",
    "TRANSFORMERS_CACHE",
    "DATA_DIR",
    "PROMPTS_DIR",
    "RESULTS_DIR",
    "get_results_dir",
    "get_cache_dir",
]
