"""Statistical helpers shared across experiment phases.

Deduplicates ``cohens_d`` and ``summary_stats`` which were previously
defined independently in ``phase2/run_phase2.py``,
``phase1/run_phase1.py``, and ``phase4/prompt_level_stats.py``.
"""

from __future__ import annotations

import numpy as np


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d for two independent samples.

    Returns ``nan`` when the pooled standard deviation is zero or when
    either sample is empty.
    """
    na, nb = len(a), len(b)
    if na == 0 or nb == 0 or na + nb - 2 == 0:
        return float("nan")
    pooled_s = np.sqrt(
        ((na - 1) * np.std(a, ddof=1) ** 2 + (nb - 1) * np.std(b, ddof=1) ** 2)
        / (na + nb - 2)
    )
    if pooled_s == 0:
        return float("nan")
    return float((np.mean(a) - np.mean(b)) / pooled_s)


def summary_stats(values: list[float], label: str) -> dict:
    """Summary statistics for a list of numeric values.

    Returns a dict with metric, n, mean, std, cv_pct, ci_95, min, max,
    p5, p95.  NaN values are excluded.
    """
    arr = np.array([v for v in values if not np.isnan(v)], dtype=float)
    n = len(arr)
    if n == 0:
        return {
            "metric": label,
            "n": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "cv_pct": float("nan"),
            "ci_95": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "p5": float("nan"),
            "p95": float("nan"),
        }
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    cv_pct = (std / mean) * 100.0 if mean != 0 else float("nan")
    ci_95 = 1.96 * std / np.sqrt(n) if n > 1 else 0.0
    return {
        "metric": label,
        "n": int(n),
        "mean": round(mean, 6),
        "std": round(std, 6),
        "cv_pct": round(cv_pct, 3),
        "ci_95": round(ci_95, 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
        "p5": round(float(np.percentile(arr, 5)), 6),
        "p95": round(float(np.percentile(arr, 95)), 6),
    }


def ci_95(values: np.ndarray) -> float:
    """95% confidence interval half-width for a sample."""
    n = len(values)
    if n < 2:
        return 0.0
    return float(1.96 * np.std(values, ddof=1) / np.sqrt(n))
