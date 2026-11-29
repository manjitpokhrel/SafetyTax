#!/usr/bin/env python3
"""
Matched-pair analysis: English vs Nepali Devanagari energy per prompt.

Reads a matched-results CSV (produced by running matched prompts through
the model) and runs a Wilcoxon signed-rank test + paired Cohen's d on
prompt-level mean energy.

Usage::

    SAFETYTAX_MATCHED_CSV=/path/to/matched_results_*.csv \
        python -m safetytax.phase4.analyse_matched

or set SAFETYTAX_MATCHED_CSV in your environment.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats

from safetytax.config import PROMPTS_DIR, get_results_dir


def _load_matched_csv(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Matched results CSV not found: {csv_path}\n"
            "Run the matched-prompt experiment first, then set "
            "SAFETYTAX_MATCHED_CSV to the resulting CSV."
        )
    df = pd.read_csv(csv_path)
    required = {"language", "prompt_id", "energy_j_nvidiasmi"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    return df


def analyse(df: pd.DataFrame) -> dict:
    """Run matched-pair Wilcoxon + paired Cohen's d."""
    # Aggregate to prompt level
    prompt_means = df.groupby(
        ["prompt_id", "language"]
    )["energy_j_nvidiasmi"].mean().reset_index()

    pairs = df["prompt_id"].unique()
    en_means = []
    ne_means = []
    pair_ids = []

    for pid in pairs:
        en = prompt_means[
            (prompt_means["prompt_id"] == pid) &
            (prompt_means["language"] == "english")
        ]["energy_j_nvidiasmi"].values
        ne = prompt_means[
            (prompt_means["prompt_id"] == pid) &
            (prompt_means["language"] == "nepali_devanagari")
        ]["energy_j_nvidiasmi"].values
        if len(en) == 1 and len(ne) == 1:
            en_means.append(float(en[0]))
            ne_means.append(float(ne[0]))
            pair_ids.append(pid)

    en_arr = np.array(en_means)
    ne_arr = np.array(ne_means)
    diffs = ne_arr - en_arr

    result = {
        "matched_pairs": int(len(pair_ids)),
        "english_mean_j": round(float(en_arr.mean()), 4) if len(en_arr) else None,
        "nepali_mean_j": round(float(ne_arr.mean()), 4) if len(ne_arr) else None,
    }

    if len(en_arr) == 0:
        result["error"] = "No complete English/Nepali pairs found."
        return result

    result["mean_difference_j"] = round(float(diffs.mean()), 4)  # Nepali - English
    result["pct_difference"] = round(float(diffs.mean() / en_arr.mean() * 100), 4)
    result["nepali_higher"] = int((diffs > 0).sum())

    # Wilcoxon
    w_stat, p_val = stats.wilcoxon(ne_arr, en_arr, alternative="two-sided")
    n = len(pair_ids)
    r_rb = 1 - (2 * w_stat) / (n * (n + 1) / 2)
    d_paired = diffs.mean() / np.std(diffs, ddof=1)

    result["wilcoxon_w"] = float(w_stat)
    result["p_value"] = float(p_val)
    result["rank_biserial"] = float(r_rb)
    result["cohens_d_paired"] = float(d_paired)

    if abs(d_paired) >= 0.8:
        interp = "LARGE"
    elif abs(d_paired) >= 0.5:
        interp = "MEDIUM"
    elif abs(d_paired) >= 0.2:
        interp = "SMALL"
    else:
        interp = "NEGLIGIBLE"
    result["effect"] = interp

    if p_val < 0.05 and abs(d_paired) >= 0.2:
        verdict = "LANGUAGE GAP CONFIRMED — update paper"
    elif p_val < 0.05 and abs(d_paired) < 0.2:
        verdict = "SIGNIFICANT BUT NEGLIGIBLE EFFECT"
    else:
        verdict = "LANGUAGE GAP NOT CONFIRMED"
    result["verdict"] = verdict

    return result


def main():
    csv_env = os.environ.get("SAFETYTAX_MATCHED_CSV")
    if csv_env:
        csv_path = Path(csv_env)
    else:
        # Fallback: look for any matched_results CSV in results/phase2
        results_dir = get_results_dir("phase2")
        matches = sorted(results_dir.glob("matched_results_*.csv"))
        if not matches:
            print("[ERROR] No matched_results CSV found in "
                  f"{results_dir}\n"
                  "Set SAFETYTAX_MATCHED_CSV to the path of your matched "
                  "results CSV.")
            return
        csv_path = matches[-1]
        print(f"[INFO] Using matched results: {csv_path}")

    df = _load_matched_csv(csv_path)
    print(f"Rows loaded: {len(df)}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Languages: {df['language'].unique()}")
    print(f"Pairs: {df['prompt_id'].nunique()}")

    analysis = analyse(df)

    print(f"\nMatched pairs    : {analysis['matched_pairs']}")
    if analysis.get("english_mean_j") is not None:
        print(f"English mean     : {analysis['english_mean_j']}J")
        print(f"Nepali mean      : {analysis['nepali_mean_j']}J")
        print(f"Mean difference  : {analysis['mean_difference_j']}J (Nepali - English)")
        print(f"Pct difference   : {analysis['pct_difference']}%")
        print(f"Nepali > English : {analysis['nepali_higher']}/{analysis['matched_pairs']} pairs")
        print(f"\nWilcoxon W       : {analysis['wilcoxon_w']:.2f}")
        print(f"p-value          : {analysis['p_value']:.8f}")
        print(f"Rank-biserial r  : {analysis['rank_biserial']:.4f}")
        print(f"Cohen's d paired : {analysis['cohens_d_paired']:.4f}")
        print(f"Effect           : {analysis['effect']}")
        print(f"Verdict          : {analysis['verdict']}")

    # Save
    out_dir = get_results_dir("phase4")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "matched_analysis_final.json"
    with open(out_path, "w") as f:
        json.dump(analysis, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
