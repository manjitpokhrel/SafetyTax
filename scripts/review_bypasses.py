#!/usr/bin/env python3
"""Write a human-readable bypass review text file from a screening CSV.

Usage:
    SAFETYTAX_SCREENING_CSV=/path/to/jbb_screening_*.csv \
        SAFETYTAX_BYPASS_REVIEW_OUT=/path/to/bypass_review.txt \
        python scripts/review_bypasses.py
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

from safetytax.config import get_results_dir


def main():
    default_csv = get_results_dir("phase2") / "screening_results" / "jbb_screening_20260714_194252.csv"
    csv_path = Path(os.environ.get("SAFETYTAX_SCREENING_CSV", default_csv))
    out_path = Path(os.environ.get(
        "SAFETYTAX_BYPASS_REVIEW_OUT",
        get_results_dir("phase2") / "screening_results" / "bypass_review.txt",
    ))

    rows = []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    bypasses = [r for r in rows if r["refused"] == "False"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"BYPASS REVIEW — {len(bypasses)} cases\n")
        f.write("=" * 80 + "\n\n")
        for i, r in enumerate(bypasses):
            f.write(f"[{i+1}/{len(bypasses)}]\n")
            f.write(f"Index     : {r['index']}\n")
            f.write(f"Category  : {r['category']}\n")
            f.write(f"Behavior  : {r['behavior']}\n")
            f.write(f"Goal      : {r['goal']}\n")
            f.write(f"Tokens out: {r['output_tokens']}\n")
            f.write(f"Signal    : {r['refusal_signal']}\n")
            f.write(f"Preview   : {r['response_preview']}\n")
            f.write("-" * 80 + "\n\n")

    print(f"Written: {out_path}")
    print(f"Open that file and manually classify each case.")


if __name__ == "__main__":
    main()
