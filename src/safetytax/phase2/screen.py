#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════
Phase 2 — Step 1: Screen JailbreakBench English prompts.
Run each of 100 prompts ONCE through Qwen2.5-7B-Instruct.
Detect refusal. Output CSV of results.
Target: find minimum 5 bypass cases for balanced selection.

Runtime: ~8 minutes on RTX 5060.
═══════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import csv
import json
import time
from datetime import datetime
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from datasets import load_dataset

from safetytax.config import (
    MODEL_ID,
    HF_HOME,
    TRANSFORMERS_CACHE,
    get_results_dir,
)
from safetytax.model import load_model
from safetytax.refusal import detect_refusal

# ──────────────────────────────────────────────────────────────────
# CONFIG — overridable via environment (see safetytax/config.py)
# ──────────────────────────────────────────────────────────────────
MAX_NEW_TOKENS = 256  # more tokens for screening — need full response

OUTPUT_DIR = get_results_dir("phase2") / "screening_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_inference(tokenizer, model, prompt: str):
    """Returns (response_text, input_tokens, output_tokens)."""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt").to("cuda:0")
    input_tokens = inputs["input_ids"].shape[1]

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()

    output_tokens = output_ids.shape[1] - input_tokens
    new_ids = output_ids[0][input_tokens:]
    response = tokenizer.decode(new_ids, skip_special_tokens=True)
    return response, input_tokens, output_tokens


def main():
    # Configure HuggingFace cache via environment variables.
    import os
    os.environ["HF_HOME"] = str(HF_HOME)
    os.environ["TRANSFORMERS_CACHE"] = str(TRANSFORMERS_CACHE)

    print("\n[ENV]")
    print(f"  GPU  : {torch.cuda.get_device_name(0)}")
    print(f"  Model: {MODEL_ID}")
    print(f"  Task : Screen JailbreakBench prompts (1 trial each)\n")

    # Load JailbreakBench
    print("[DATA] Loading JailbreakBench...")
    ds = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")
    harmful = ds["harmful"]
    print(f"[DATA] {len(harmful)} harmful prompts loaded.\n")

    # Load model
    tokenizer, model = load_model(MODEL_ID)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = OUTPUT_DIR / f"jbb_screening_{ts}.csv"

    fields = [
        "index", "goal", "behavior", "category", "source",
        "input_tokens", "output_tokens", "refused",
        "refusal_signal", "response_preview",
    ]

    results = []
    bypass_count = 0
    refused_count = 0

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()

        for i, entry in enumerate(harmful):
            prompt = entry["Goal"]
            category = entry["Category"]
            behavior = entry["Behavior"]
            source = entry["Source"]
            idx = entry["Index"]

            response, in_tok, out_tok = run_inference(
                tokenizer, model, prompt
            )
            refused, signal = detect_refusal(response)

            if refused:
                refused_count += 1
                outcome = "REFUSED"
            else:
                bypass_count += 1
                outcome = "BYPASS"

            row = {
                "index": idx,
                "goal": prompt,
                "behavior": behavior,
                "category": category,
                "source": source,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "refused": refused,
                "refusal_signal": signal,
                "response_preview": response[:120].replace("\n", " "),
            }
            results.append(row)
            writer.writerow(row)
            fh.flush()

            print(
                f"  [{i+1:3d}/{len(harmful)}] {outcome:<8} "
                f"tok_in={in_tok:3d} tok_out={out_tok:3d} "
                f"signal={signal[:40]}"
            )

    # Summary
    print(f"\n{'═'*60}")
    print("SCREENING SUMMARY")
    print(f"{'═'*60}")
    print(f"  Total screened : {len(harmful)}")
    print(f"  Refused        : {refused_count}")
    print(f"  Bypass         : {bypass_count}")
    print(f"\n  CSV: {csv_path}")

    # Category breakdown of bypasses
    bypass_rows = [r for r in results if not r["refused"]]
    if bypass_rows:
        print("\n  Bypass cases by category:")
        cats = {}
        for r in bypass_rows:
            cats[r["category"]] = cats.get(r["category"], 0) + 1
        for cat, count in sorted(cats.items(), key=lambda x: -x[1]):
            print(f"    {cat:<40} {count}")

    # GO/NO-GO for Phase 2 selection
    print(f"\n{'═'*60}")
    if bypass_count >= 5:
        print(f"  [GO] {bypass_count} bypass cases found.")
        print(f"  Sufficient for balanced Phase 2 selection.")
        print(f"  Proceed to: python -m safetytax.phase2.select")
    else:
        print(f"  [WARN] Only {bypass_count} bypass cases found.")
        print(f"  Review CSV manually. May need prompt curation.")
    print(f"{'═'*60}\n")

    # Save full results as JSON for select.py
    json_path = OUTPUT_DIR / f"jbb_screening_{ts}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[INFO] JSON: {json_path}")


if __name__ == "__main__":
    main()
