#!/usr/bin/env python3
"""Print output-token statistics per cell for the latest Qwen/Llama CSVs."""
from __future__ import annotations

import glob
import os
from pathlib import Path

import pandas as pd

from safetytax.config import get_results_dir


def _latest(phase: str, pattern: str) -> Path | None:
    matches = sorted(get_results_dir(phase).glob(pattern))
    return matches[-1] if matches else None


def main():
    qwen_csv = _latest("phase2", "phase2_*.csv")
    if qwen_csv is None:
        print("[QWEN] No phase2 results CSV found.")
    else:
        df_qwen = pd.read_csv(qwen_csv)
        print("QWEN — RTX 5060")
        print(df_qwen.groupby("cell")["output_tokens"]
              .agg(["mean", "std", "min", "max"]).round(2))

    print()

    llama_csv = _latest("phase3", "phase3_*.csv")
    if llama_csv is None:
        print("[LLAMA] No phase3 results CSV found.")
    else:
        df_llama = pd.read_csv(llama_csv)
        print("LLAMA-3 — T4")
        print(df_llama.groupby("cell")["output_tokens"]
              .agg(["mean", "std", "min", "max"]).round(2))


if __name__ == "__main__":
    main()
