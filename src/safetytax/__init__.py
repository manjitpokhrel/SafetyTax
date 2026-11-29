"""SafetyTax — Measuring the Language-Dependent Computational Cost of LLM Safety.

Package provides shared instrumentation, model loading, refusal detection,
statistics, and plotting helpers used across all experiment phases.
"""

from .config import (
    PROJECT_ROOT,
    MODEL_ID,
    HF_HOME,
    TRANSFORMERS_CACHE,
    DATA_DIR,
    RESULTS_DIR,
    PROMPTS_DIR,
    get_results_dir,
    get_cache_dir,
)

__all__ = [
    "PROJECT_ROOT",
    "MODEL_ID",
    "HF_HOME",
    "TRANSFORMERS_CACHE",
    "DATA_DIR",
    "RESULTS_DIR",
    "PROMPTS_DIR",
    "get_results_dir",
    "get_cache_dir",
]
