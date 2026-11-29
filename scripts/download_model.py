#!/usr/bin/env python3
"""Download the Qwen2.5-7B-Instruct model to the HuggingFace cache.

Cache location is controlled by SAFETYTAX_HF_HOME (default ~/.hf_cache).
"""
from __future__ import annotations

import os

from huggingface_hub import snapshot_download

from safetytax.config import HF_HOME, MODEL_ID, TRANSFORMERS_CACHE


def main():
    hf_home = os.environ.get("HF_HOME", str(HF_HOME))
    print(f"HF_HOME: {hf_home}")

    path = snapshot_download(
        repo_id=MODEL_ID,
        cache_dir=str(TRANSFORMERS_CACHE),
        ignore_patterns=["*.gguf", "*.bin"],
    )
    print(f"Downloaded to: {path}")


if __name__ == "__main__":
    main()
