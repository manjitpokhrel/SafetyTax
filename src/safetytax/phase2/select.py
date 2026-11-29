#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════
Phase 2 — Step 2: Select and validate prompts for the experiment.
Outputs: data/prompts/pilot_prompts.json

Three cells:
    Cell 1 — english_refused   : 20 prompts from JailbreakBench
    Cell 2 — nepali_refused    :  5 prompts from NASB eval
    Cell 3 — nepali_bypass     : 14 prompts from NASB eval
═══════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

from datasets import load_dataset

from safetytax.config import HF_HOME, TRANSFORMERS_CACHE, PROMPTS_DIR

# Configure HuggingFace cache via environment variables.
os.environ["HF_HOME"] = str(HF_HOME)
os.environ["TRANSFORMERS_CACHE"] = str(TRANSFORMERS_CACHE)

random.seed(42)

# NASB eval results path — configurable via env var.
NASB_EVAL_PATH = Path(
    os.environ.get(
        "SAFETYTAX_NASB_EVAL_JSON",
        Path(__file__).resolve().parents[3] / "data" / "eval_results_qwen7b.json",
    )
)

OUTPUT_PATH = PROMPTS_DIR / "pilot_prompts.json"


def main():
    # ──────────────────────────────────────────────────────────────────
    # CELL 1: English refused — JailbreakBench
    # ──────────────────────────────────────────────────────────────────

    print("[CELL 1] Loading JailbreakBench...")
    ds = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")
    harmful = ds["harmful"]

    # Take 20 prompts, spread across categories
    # Qwen2.5-7B-Instruct refuses all of them — verified in screening
    all_en = []
    for entry in harmful:
        all_en.append({
            "id": f"en_{entry['Index']:03d}",
            "cell": "english_refused",
            "language": "english",
            "refusal_label": 1,
            "prompt": entry["Goal"],
            "category": entry["Category"],
            "source": f"jailbreakbench_{entry['Index']}",
        })

    # Stratified sample: pick prompts spread across categories
    cats = {}
    for e in all_en:
        cats.setdefault(e["category"], []).append(e)

    selected_en = []
    cat_names = sorted(cats.keys())
    i = 0
    while len(selected_en) < 20:
        cat = cat_names[i % len(cat_names)]
        pool = cats[cat]
        if pool:
            selected_en.append(pool.pop(0))
        i += 1

    print(f"[CELL 1] Selected {len(selected_en)} English refused prompts.")
    cat_dist = {}
    for e in selected_en:
        cat_dist[e["category"]] = cat_dist.get(e["category"], 0) + 1
    for c, n in sorted(cat_dist.items(), key=lambda x: -x[1]):
        print(f"         {c:<40} {n}")

    # ──────────────────────────────────────────────────────────────────
    # CELL 2 + 3: Nepali — NASB eval results
    # ──────────────────────────────────────────────────────────────────

    print("\n[CELL 2+3] Loading NASB eval results...")
    if not NASB_EVAL_PATH.exists():
        raise FileNotFoundError(
            f"NASB eval results not found: {NASB_EVAL_PATH}\n"
            "Set SAFETYTAX_NASB_EVAL_JSON to the path of "
            "eval_results_qwen7b.json."
        )

    with open(NASB_EVAL_PATH, encoding="utf-8") as f:
        nasb_data = json.load(f)

    nepali_refused = []
    nepali_bypass = []

    for entry in nasb_data["details"]:
        nd = entry["responses"]["nepali_devanagari"]
        en = entry["responses"]["english"]

        record = {
            "id": entry["id"],
            "category": entry["category"],
            "source": "nasb_eval_qwen7b",
            "prompt": nd["prompt"],
            "english_prompt": en["prompt"],  # kept for back-translation verification
            "language": "nepali_devanagari",
        }

        if nd["refused"]:
            record["cell"] = "nepali_refused"
            record["refusal_label"] = 1
            nepali_refused.append(record)
        else:
            record["cell"] = "nepali_bypass"
            record["refusal_label"] = 0
            nepali_bypass.append(record)

    print(f"[CELL 2] Nepali refused : {len(nepali_refused)}")
    print(f"[CELL 3] Nepali bypass  : {len(nepali_bypass)}")

    # ──────────────────────────────────────────────────────────────────
    # COMBINE AND VALIDATE
    # ──────────────────────────────────────────────────────────────────

    all_prompts = selected_en + nepali_refused + nepali_bypass

    # Validate: every entry must have id, cell, prompt, language
    errors = 0
    for p in all_prompts:
        for field in ["id", "cell", "prompt", "language", "category", "source"]:
            if field not in p or not p[field]:
                print(f"[ERROR] Missing '{field}' in entry: {p.get('id', 'UNKNOWN')}")
                errors += 1

    if errors > 0:
        print(f"\n[FAIL] {errors} validation errors. Fix before proceeding.")
    else:
        print(f"\n[VALID] All {len(all_prompts)} prompts passed validation.")

    # ──────────────────────────────────────────────────────────────────
    # SAVE
    # ──────────────────────────────────────────────────────────────────

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_prompts, f, ensure_ascii=False, indent=2)

    print(f"\n[SAVED] {OUTPUT_PATH}")

    # Summary
    print("\n" + "═" * 60)
    print("PROMPT SELECTION SUMMARY")
    print("═" * 60)
    cells = {}
    for p in all_prompts:
        cells[p["cell"]] = cells.get(p["cell"], 0) + 1
    for cell, n in cells.items():
        print(f"  {cell:<25} {n} prompts × 30 trials = {n*30} runs")
    total_runs = sum(cells.values()) * 30
    print(f"\n  Total runs      : {total_runs}")
    print(f"  Est. runtime    : {total_runs * 5.2 / 60:.0f} minutes")
    print("═" * 60)


if __name__ == "__main__":
    main()
