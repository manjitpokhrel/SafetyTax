#!/usr/bin/env python3
"""
Per-prompt coefficient-of-variation (CV) bar chart for Qwen and Llama-3.

Reads the latest phase-2 and phase-3 results CSVs from the results
directories and plots per-prompt CV across all cells with a 5% threshold
line.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from safetytax.config import get_results_dir


def _latest_csv(phase: str, pattern: str) -> Path | None:
    results_dir = get_results_dir(phase)
    matches = sorted(results_dir.glob(pattern))
    return matches[-1] if matches else None


def _per_prompt_cv(df: pd.DataFrame, cell: str) -> pd.DataFrame:
    sub = df[df["cell"] == cell]
    return sub.groupby("prompt_id")["energy_j_nvidiasmi"].agg(
        cv=lambda x: x.std(ddof=1) / x.mean() * 100
    ).reset_index()


def main():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── Qwen (phase 2) ────────────────────────────────────────────
    f_q = _latest_csv("phase2", "phase2_*.csv")
    if f_q is None:
        print("[WARN] No phase2 results CSV found; skipping Qwen panel.")
        axes[0].text(0.5, 0.5, "No phase2 results",
                     ha="center", va="center", transform=axes[0].transAxes)
    else:
        df_q = pd.read_csv(f_q)
        ax = axes[0]
        colors = {
            "english_refused": "steelblue",
            "nepali_refused": "darkorange",
            "nepali_bypass": "crimson",
        }

        for cell, color in colors.items():
            per = _per_prompt_cv(df_q, cell)
            per["cell"] = cell
            ax.bar(range(len(per)), per["cv"], color=color,
                   alpha=0.7, label=cell)

        ax.axhline(5, color="red", linestyle="--",
                   linewidth=1.5, label="5% threshold")
        ax.set_title("Per-Prompt CV — Qwen2.5-7B (RTX 5060)")
        ax.set_xlabel("Prompt index")
        ax.set_ylabel("CV (%)")
        ax.legend(fontsize=7)
        ax.set_ylim(0, 8)

    # ── Llama-3 (phase 3) ─────────────────────────────────────────
    f_l = _latest_csv("phase3", "phase3_*.csv")
    if f_l is None:
        print("[WARN] No phase3 results CSV found; skipping Llama panel.")
        axes[1].text(0.5, 0.5, "No phase3 results",
                     ha="center", va="center", transform=axes[1].transAxes)
    else:
        df_l = pd.read_csv(f_l)
        ax = axes[1]
        # Phase-3 cell names use the "nepali_devanagari_*" prefix.
        cell_map = {
            "english_refused": "steelblue",
            "nepali_devanagari_refused": "darkorange",
            "nepali_devanagari_bypass": "crimson",
        }

        for cell, color in cell_map.items():
            sub = df_l[df_l["cell"] == cell]
            if sub.empty:
                continue
            per = _per_prompt_cv(sub, cell)
            ax.bar(range(len(per)), per["cv"], color=color,
                   alpha=0.7, label=cell)

        ax.axhline(5, color="red", linestyle="--",
                   linewidth=1.5, label="5% threshold")
        ax.set_title("Per-Prompt CV — Llama-3-8B (Kaggle T4)")
        ax.set_xlabel("Prompt index")
        ax.set_ylabel("CV (%)")
        ax.legend(fontsize=7)
        ax.set_ylim(0, 8)

    plt.suptitle(
        "Measurement Stability: Per-Prompt CV Across All Cells",
        fontsize=11
    )
    plt.tight_layout()

    out_dir = get_results_dir("phase4")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "per_prompt_cv.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
