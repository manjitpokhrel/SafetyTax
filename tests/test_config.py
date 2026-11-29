"""Unit tests for configuration path resolution."""
import os
import tempfile
from pathlib import Path

import pytest

# Re-import config fresh for each test to pick up env overrides.


def test_project_root_exists():
    from safetytax.config import PROJECT_ROOT
    assert PROJECT_ROOT.exists()
    assert (PROJECT_ROOT / "src" / "safetytax").exists()


def test_default_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("SAFETYTAX_ROOT", str(tmp_path))
    monkeypatch.setenv("SAFETYTAX_HF_HOME", str(tmp_path / ".hf_cache"))
    monkeypatch.setenv("SAFETYTAX_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SAFETYTAX_RESULTS_DIR", str(tmp_path / "results"))

    # Force re-import
    import importlib
    import safetytax.config as cfg
    importlib.reload(cfg)

    assert cfg.HF_HOME == tmp_path / ".hf_cache"
    assert cfg.DATA_DIR == tmp_path / "data"
    assert cfg.RESULTS_DIR == tmp_path / "results"
    assert cfg.get_results_dir("phase1") == tmp_path / "results" / "phase1"


def test_model_id_default():
    from safetytax.config import MODEL_ID
    assert MODEL_ID == "Qwen/Qwen2.5-7B-Instruct"
