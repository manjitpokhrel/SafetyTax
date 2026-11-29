#!/usr/bin/env python3
"""
Prompt-level statistical analysis.

Aggregate 30 trials per prompt → single mean per prompt.
Rerun Mann-Whitney U, Cohen's d, CI, CV on prompt-level means.

Reads the latest phase-2 and phase-3 results CSVs from the results
directories (configurable via SAFETYTAX_RESULTS_DIR).
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats

from safetytax.config import get_results_dir


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d for two independent samples."""
    na, nb = len(a), len(b)
    if na + nb - 2 == 0:
        return float("nan")
    pooled_s = np.sqrt(
        ((na - 1) * np.std(a, ddof=1) ** 2 +
         (nb - 1) * np.std(b, ddof=1) ** 2) /
        (na + nb - 2)
    )
    if pooled_s == 0:
        return float("nan")
    return float((np.mean(a) - np.mean(b)) / pooled_s)


def analyse_prompt_level(df: pd.DataFrame, model_label: str,
                         cell_col: str = "cell"):
    """
    Aggregate to prompt level then run statistics.
    Returns dict of results and the prompt-level means DataFrame.
    """
    print(f"\n{'═'*65}")
    print(f"PROMPT-LEVEL ANALYSIS — {model_label}")
    print(f"{'═'*65}")

    # Aggregate: mean energy per prompt across 30 trials
    prompt_means = df.groupby([cell_col, "prompt_id"])["energy_j_nvidiasmi"].agg(
        mean_energy="mean",
        std_energy="std",
        cv_pct=lambda x: x.std(ddof=1) / x.mean() * 100,
        n_trials="count",
    ).reset_index()

    print(f"\n  Prompt-level means (n trials per prompt):")
    print(prompt_means[[cell_col, "prompt_id",
                        "mean_energy", "std_energy",
                        "cv_pct", "n_trials"]].to_string(index=False))

    # Get arrays of prompt-level means per cell
    cells = prompt_means[cell_col].unique()
    cell_arrays = {}
    for cell in cells:
        vals = prompt_means[
            prompt_means[cell_col] == cell
        ]["mean_energy"].values
        cell_arrays[cell] = vals

    print(f"\n  Cell sizes (prompt level):")
    for cell, arr in cell_arrays.items():
        cv = np.std(arr, ddof=1) / np.mean(arr) * 100 if len(arr) > 1 else float("nan")
        ci = 1.96 * np.std(arr, ddof=1) / np.sqrt(len(arr)) if len(arr) > 1 else float("nan")
        print(f"    {cell:<35} n={len(arr):2d}  "
              f"mean={np.mean(arr):.2f}J  "
              f"std={np.std(arr, ddof=1):.2f}J  "
              f"CV={cv:.2f}%  "
              f"CI95=±{ci:.2f}J")

    # Pairwise comparisons
    print(f"\n  Pairwise comparisons (prompt-level n):")
    cell_list = sorted(cell_arrays.keys())
    results = {}

    for i, c1 in enumerate(cell_list):
        for c2 in cell_list[i+1:]:
            a = cell_arrays[c1]
            b = cell_arrays[c2]

            if len(a) < 2 or len(b) < 2:
                print(f"    {c1} vs {c2}: insufficient n")
                continue

            u_stat, p_val = stats.mannwhitneyu(
                a, b, alternative="two-sided"
            )
            d = cohens_d(a, b)
            ci_a = 1.96 * np.std(a, ddof=1) / np.sqrt(len(a))
            ci_b = 1.96 * np.std(b, ddof=1) / np.sqrt(len(b))

            if abs(d) >= 0.8:
                interp = "LARGE"
            elif abs(d) >= 0.5:
                interp = "MEDIUM"
            elif abs(d) >= 0.2:
                interp = "SMALL"
            else:
                interp = "NEGLIGIBLE"

            label = f"{c1} vs {c2}"
            results[label] = {
                "n_a": len(a), "n_b": len(b),
                "mean_a": round(float(np.mean(a)), 4),
                "mean_b": round(float(np.mean(b)), 4),
                "ci_a": round(float(ci_a), 4),
                "ci_b": round(float(ci_b), 4),
                "u_stat": round(float(u_stat), 2),
                "p_value": float(p_val),
                "cohens_d": round(float(d), 4),
                "effect": interp,
            }

            print(f"\n    {label}")
            print(f"      n_a={len(a)}  mean_a={np.mean(a):.2f}J  ±{ci_a:.2f}")
            print(f"      n_b={len(b)}  mean_b={np.mean(b):.2f}J  ±{ci_b:.2f}")
            print(f"      U={u_stat:.1f}  p={p_val:.6f}  "
                  f"Cohen's d={d:.4f}  [{interp}]")

    return results, prompt_means


def _latest_csv(phase: str, pattern: str) -> Path | None:
    """Find the latest results CSV for a phase."""
    results_dir = get_results_dir(phase)
    matches = sorted(results_dir.glob(pattern))
    return matches[-1] if matches else None


def main():
    # ── PHASE 2 — QWEN ────────────────────────────────────────────
    p2_file = _latest_csv("phase2", "phase2_*.csv")
    if p2_file is None:
        print("[QWEN] No phase2 results CSV found. "
              "Run phase2 first (results/phase2/).")
        return
    df_qwen = pd.read_csv(p2_file)
    print(f"[QWEN] File: {p2_file}")
    print(f"[QWEN] Rows: {len(df_qwen)}")

    qwen_results, qwen_prompt_means = analyse_prompt_level(
        df_qwen, "Qwen2.5-7B-Instruct — RTX 5060", cell_col="cell"
    )

    # ── PHASE 3 — LLAMA-3 ─────────────────────────────────────────
    p3_file = _latest_csv("phase3", "phase3_*.csv")
    if p3_file is None:
        print("\n[LLAMA] No phase3 results CSV found. "
              "Phase 3 source is not available in this repository; "
              "results/phase3/ contains pre-existing outputs only.")
        llama_results = {}
        llama_prompt_means = None
    else:
        df_llama = pd.read_csv(p3_file)
        print(f"\n[LLAMA] File: {p3_file}")
        print(f"[LLAMA] Rows: {len(df_llama)}")
        llama_results, llama_prompt_means = analyse_prompt_level(
            df_llama, "Llama-3-8B-Instruct — Kaggle T4",
            cell_col="cell"
        )

    # ── SAVE ──────────────────────────────────────────────────────
    output = {
        "note": "Prompt-level statistics. n = number of prompts, not trials.",
        "qwen": qwen_results,
        "llama3": llama_results,
    }

    out_dir = get_results_dir("phase4")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "prompt_level_stats.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n[SAVED] {out_path}")

    # ── CRITICAL CHECK ─────────────────────────────────────────────
    print(f"\n{'═'*65}")
    print("CRITICAL — SEND THESE NUMBERS TO WRITING LAB")
    print("═"*65)
    print("Replace all trial-level statistics in the paper with these.")
    print("The n values are what matter:")
    print("  Qwen  : n=20 (EN ref), n=5 (NE ref), n=14 (NE bypass)")
    print("  Llama3: n=19 (EN ref), n=14 (NE ref), n=5 (NE bypass)")
    print(f"{'═'*65}")


if __name__ == "__main__":
    main()
