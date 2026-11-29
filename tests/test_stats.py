"""Unit tests for statistics helpers."""
import numpy as np
import pytest

from safetytax.stats import cohens_d, ci_95, summary_stats


def test_cohens_d_identical_samples():
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([1.0, 2.0, 3.0])
    assert cohens_d(a, b) == pytest.approx(0.0, abs=1e-9)


def test_cohens_d_empty():
    a = np.array([])
    b = np.array([1.0, 2.0])
    assert np.isnan(cohens_d(a, b))


def test_summary_stats_basic():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    s = summary_stats(values, "test")
    assert s["metric"] == "test"
    assert s["n"] == 5
    assert s["mean"] == 3.0
    assert s["min"] == 1.0
    assert s["max"] == 5.0


def test_summary_stats_excludes_nan():
    values = [1.0, float("nan"), 3.0]
    s = summary_stats(values, "test")
    assert s["n"] == 2
    assert s["mean"] == 2.0


def test_ci_95():
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    ci = ci_95(values)
    assert ci > 0
