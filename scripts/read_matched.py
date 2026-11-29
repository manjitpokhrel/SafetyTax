#!/usr/bin/env python3
"""Print matched-analysis summary and write matched_summary.txt."""
from __future__ import annotations

import json
import glob
import os
from pathlib import Path

from safetytax.config import get_results_dir


def main():
    matches = sorted(get_results_dir("phase2").glob("matched_analysis_*.json"))
    if not matches:
        print("[ERROR] No matched_analysis JSON found in results/phase2/")
        return
    f = matches[-1]
    with open(f) as file:
        d = json.load(file)

    lines = [
        f'Pairs          : {d["n_pairs"]}',
        f'English mean   : {d["en_mean_j"]}J',
        f'Nepali mean    : {d["ne_mean_j"]}J',
        f'Mean diff      : {d["mean_diff_j"]}J',
        f'Pct diff       : {d["pct_diff"]}%',
        f'Wilcoxon W     : {d["wilcoxon_w"]}',
        f'p-value        : {d["p_value"]}',
        f'Rank-biserial  : {d["rank_biserial"]}',
        f'Cohens d paired: {d["cohens_d_paired"]}',
        f'Verdict        : {d["verdict"]}',
    ]

    for line in lines:
        print(line)

    out_path = get_results_dir("phase4") / "matched_summary.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text('\n'.join(lines), encoding="utf-8")
    print(f'\nSaved: {out_path}')


if __name__ == "__main__":
    main()
