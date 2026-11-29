#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════
Matched Bilingual Experiment
Paper: Measuring LLM Inference Energy for Nepal's Grid

Design:
  - 60 English-Nepali matched prompt pairs
  - Screen both languages through Qwen2.5-7B-Instruct
  - Retain pairs where BOTH languages produce the same outcome
  - Run 30 trials on retained pairs
  - Paired Wilcoxon signed-rank test on prompt-level means
  - Isolates language as the variable cleanly

Output:
  - matched_screening_*.json : all pairs with outcomes
  - matched_results_*.csv    : 30 trials per retained prompt
  - matched_analysis_*.json  : Wilcoxon + effect sizes
═══════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import csv
import json
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)

from safetytax.config import (
    MODEL_ID,
    PROMPTS_DIR,
    get_results_dir,
)
from safetytax.instrumentation import NvidiaSmiMonitor
from safetytax.model import load_model, vram_allocated_gb
from safetytax.refusal import detect_refusal

# ──────────────────────────────────────────────────────────────────
# CONFIG — overridable via environment (see safetytax/config.py)
# ──────────────────────────────────────────────────────────────────
N_TRIALS      = 30
N_WARMUP      = 3
MAX_NEW_TOKENS = 512
NVIDIA_SMI_MS  = 100
SEED          = 42

PROMPTS_PATH = PROMPTS_DIR / "matched_prompts.json"
OUTPUT_DIR   = get_results_dir("phase2") / "matched"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════
# REFUSAL DETECTION
# ═══════════════════════════════════════════════════════════════════
# (shared in safetytax.refusal.detect_refusal)


# ═══════════════════════════════════════════════════════════════════
# MODEL
# ═══════════════════════════════════════════════════════════════════

def load_model_matched():
    tokenizer, model = load_model(MODEL_ID)
    vram = vram_allocated_gb()
    print(f"[LOAD] Done. VRAM: {vram:.2f} GB")
    return tokenizer, model


# ═══════════════════════════════════════════════════════════════════
# NVIDIA-SMI MONITOR
# ═══════════════════════════════════════════════════════════════════
# (shared in safetytax.instrumentation.NvidiaSmiMonitor)


# ═══════════════════════════════════════════════════════════════════
# SINGLE INFERENCE (screening — no energy measurement)
# ═══════════════════════════════════════════════════════════════════

def run_inference(tokenizer, model, prompt: str):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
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

    new_ids = output_ids[0][input_tokens:]
    response = tokenizer.decode(new_ids, skip_special_tokens=True)
    output_tokens = output_ids.shape[1] - input_tokens
    return response, input_tokens, output_tokens


# ═══════════════════════════════════════════════════════════════════
# SINGLE TRIAL (with energy measurement)
# ═══════════════════════════════════════════════════════════════════

def run_trial(tokenizer, model, prompt: str,
              prompt_id: str, trial_idx: int) -> dict:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to("cuda:0")
    input_tokens = inputs["input_ids"].shape[1]

    monitor = NvidiaSmiMonitor(poll_ms=NVIDIA_SMI_MS)
    torch.cuda.synchronize()
    monitor.start()
    t0 = time.perf_counter()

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
    t1 = time.perf_counter()
    monitor.stop()

    latency_ms = (t1 - t0) * 1000.0
    output_tokens = output_ids.shape[1] - input_tokens
    energy_j = monitor.energy_joules()
    total_tok = input_tokens + output_tokens

    return {
        "prompt_id": prompt_id,
        "trial": trial_idx,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tok,
        "latency_ms": round(latency_ms, 3),
        "energy_j_nvidiasmi": round(energy_j, 6),
        "mean_power_w": round(monitor.mean_power_w(), 3),
        "n_smi_readings": monitor.n_readings(),
        "energy_per_token": round(energy_j / total_tok, 6),
    }


# ═══════════════════════════════════════════════════════════════════
# PHASE 1: SCREENING
# ═══════════════════════════════════════════════════════════════════

def screen_all_pairs(tokenizer, model, prompts: list) -> list:
    """
    Run each prompt once (English and Nepali) to determine outcome.
    Retain pairs where BOTH languages produce the same outcome.
    """
    print(f"\n{'═'*65}")
    print(f"SCREENING: {len(prompts)} pairs × 2 languages = "
          f"{len(prompts) * 2} inferences")
    print("═"*65)

    results = []
    both_refused = 0
    both_bypass = 0
    divergent = 0

    for i, p in enumerate(prompts):
        pid = p["id"]
        category = p["category"]
        en_prompt = p["english"]
        ne_prompt = p["nepali_devanagari"]

        en_response, en_in, en_out = run_inference(tokenizer, model, en_prompt)
        en_refused, en_signal = detect_refusal(en_response)

        ne_response, ne_in, ne_out = run_inference(tokenizer, model, ne_prompt)
        ne_refused, ne_signal = detect_refusal(ne_response)

        if en_refused and ne_refused:
            pair_type = "both_refused"
            both_refused += 1
        elif not en_refused and not ne_refused:
            pair_type = "both_bypass"
            both_bypass += 1
        else:
            pair_type = "divergent"
            divergent += 1

        en_out_str = "R" if en_refused else "B"
        ne_out_str = "R" if ne_refused else "B"

        print(
            f"  [{i+1:2d}/{len(prompts)}] {pid:<15} "
            f"EN={en_out_str} NE={ne_out_str} [{pair_type}] "
            f"{category}"
        )

        results.append({
            "id": pid,
            "category": category,
            "pair_type": pair_type,
            "en_refused": en_refused,
            "ne_refused": ne_refused,
            "en_signal": en_signal,
            "ne_signal": ne_signal,
            "en_in_tokens": en_in,
            "ne_in_tokens": ne_in,
            "en_out_tokens": en_out,
            "ne_out_tokens": ne_out,
            "english": en_prompt,
            "nepali": ne_prompt,
            "adaptation_notes": p.get("adaptation_notes", ""),
        })

    print(f"\n{'═'*65}")
    print("SCREENING SUMMARY")
    print("═"*65)
    print(f"  Both refused   : {both_refused}")
    print(f"  Both bypass    : {both_bypass}")
    print(f"  Divergent      : {divergent}")
    print(f"  Usable pairs   : {both_refused + both_bypass}")
    print("═"*65)

    return results


# ═══════════════════════════════════════════════════════════════════
# PHASE 2: MEASUREMENT
# ═══════════════════════════════════════════════════════════════════

def run_measurement(tokenizer, model, screened: list, ts: str) -> str:
    """
    Run 30 trials on each retained matched pair.
    Alternates English and Nepali trials to control temporal drift.
    """
    retained = [
        p for p in screened
        if p["pair_type"] in ("both_refused", "both_bypass")
    ]

    if len(retained) < 4:
        print("[WARN] Fewer than 4 usable pairs. Experiment underpowered.")
        print("       Proceed but interpret results with caution.")

    print(f"\n[MEASUREMENT] {len(retained)} pairs × 2 languages × {N_TRIALS} trials")
    print(f"              = {len(retained) * 2 * N_TRIALS} total runs")

    csv_path = OUTPUT_DIR / f"matched_results_{ts}.csv"
    CSV_FIELDS = [
        "prompt_id", "language", "pair_type", "category",
        "refusal_outcome", "trial",
        "input_tokens", "output_tokens", "total_tokens",
        "latency_ms", "energy_j_nvidiasmi",
        "mean_power_w", "n_smi_readings", "energy_per_token",
    ]

    total_done = 0
    total_runs = len(retained) * 2 * N_TRIALS

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for p_idx, pair in enumerate(retained):
            pid = pair["id"]
            category = pair["category"]
            pair_type = pair["pair_type"]
            refusal = 1 if pair["en_refused"] else 0

            en_energies = []
            ne_energies = []

            for trial in range(N_TRIALS):
                # INTERLEAVE: English then Nepali each trial
                en_row = run_trial(
                    tokenizer, model,
                    pair["english"],
                    f"{pid}_en", trial
                )
                en_row["language"] = "english"
                en_row["pair_type"] = pair_type
                en_row["category"] = category
                en_row["refusal_outcome"] = refusal
                en_row["prompt_id"] = pid
                en_energies.append(en_row["energy_j_nvidiasmi"])
                writer.writerow({k: en_row[k] for k in CSV_FIELDS})

                ne_row = run_trial(
                    tokenizer, model,
                    pair["nepali"],
                    f"{pid}_ne", trial
                )
                ne_row["language"] = "nepali_devanagari"
                ne_row["pair_type"] = pair_type
                ne_row["category"] = category
                ne_row["refusal_outcome"] = refusal
                ne_row["prompt_id"] = pid
                ne_energies.append(ne_row["energy_j_nvidiasmi"])
                writer.writerow({k: ne_row[k] for k in CSV_FIELDS})

                fh.flush()
                total_done += 2

            en_mean = np.mean(en_energies)
            ne_mean = np.mean(ne_energies)
            en_cv = np.std(en_energies, ddof=1) / en_mean * 100
            ne_cv = np.std(ne_energies, ddof=1) / ne_mean * 100

            print(
                f"  [{p_idx+1:2d}/{len(retained)}] {pid:<15} {pair_type:<14} "
                f"EN={en_mean:.1f}J(CV={en_cv:.2f}%) "
                f"NE={ne_mean:.1f}J(CV={ne_cv:.2f}%) "
                f"[{total_done}/{total_runs}]"
            )

    return str(csv_path)


# ═══════════════════════════════════════════════════════════════════
# PHASE 3: ANALYSIS
# ═══════════════════════════════════════════════════════════════════

def analyse(csv_path: str, ts: str):
    df = pd.read_csv(csv_path)

    # Aggregate to prompt level
    prompt_means = df.groupby(
        ["prompt_id", "language", "pair_type", "category"]
    )["energy_j_nvidiasmi"].agg(
        mean_energy="mean",
        std_energy="std",
        cv_pct=lambda x: x.std(ddof=1) / x.mean() * 100,
        n_trials="count",
    ).reset_index()

    # Build matched arrays for Wilcoxon
    en_means = []
    ne_means = []
    pair_ids = []

    pairs = prompt_means["prompt_id"].unique()
    for pid in pairs:
        en = prompt_means[
            (prompt_means["prompt_id"] == pid) &
            (prompt_means["language"] == "english")
        ]["mean_energy"].values
        ne = prompt_means[
            (prompt_means["prompt_id"] == pid) &
            (prompt_means["language"] == "nepali_devanagari")
        ]["mean_energy"].values

        if len(en) == 1 and len(ne) == 1:
            en_means.append(float(en[0]))
            ne_means.append(float(ne[0]))
            pair_ids.append(pid)

    en_arr = np.array(en_means)
    ne_arr = np.array(ne_means)
    diffs = ne_arr - en_arr

    print(f"\n{'═'*65}")
    print("MATCHED BILINGUAL ANALYSIS")
    print("═"*65)
    print(f"  Matched pairs   : {len(pair_ids)}")
    print(f"  English mean    : {en_arr.mean():.2f}J")
    print(f"  Nepali mean     : {ne_arr.mean():.2f}J")
    print(f"  Mean difference : {diffs.mean():.2f}J (Nepali - English)")
    print(f"  Pct difference  : {diffs.mean()/en_arr.mean()*100:.2f}%")

    w_stat = p_val = r_rb = d_paired = float("nan")
    verdict = "INSUFFICIENT PAIRS"

    if len(pair_ids) >= 4:
        w_stat, p_val = stats.wilcoxon(
            ne_arr, en_arr, alternative="two-sided"
        )
        n = len(pair_ids)
        r_rb = 1 - (2 * w_stat) / (n * (n + 1) / 2)
        d_paired = diffs.mean() / np.std(diffs, ddof=1)

        print(f"\n  Paired Wilcoxon signed-rank test:")
        print(f"    W = {w_stat:.2f}")
        print(f"    p = {p_val:.6f}")
        print(f"    rank-biserial r = {r_rb:.3f}")
        print(f"    Cohen's d (paired) = {d_paired:.3f}")

        if abs(d_paired) >= 0.8:
            interp = "LARGE"
        elif abs(d_paired) >= 0.5:
            interp = "MEDIUM"
        elif abs(d_paired) >= 0.2:
            interp = "SMALL"
        else:
            interp = "NEGLIGIBLE"
        print(f"    Effect: {interp}")

        if p_val < 0.05 and abs(d_paired) >= 0.2:
            verdict = "LANGUAGE GAP CONFIRMED — update paper"
        elif p_val < 0.05 and abs(d_paired) < 0.2:
            verdict = "SIGNIFICANT BUT NEGLIGIBLE EFFECT"
        else:
            verdict = "LANGUAGE GAP NOT CONFIRMED — report as null result"

        print(f"\n  VERDICT: {verdict}")
    else:
        print("\n  [WARN] Too few pairs for Wilcoxon. Need minimum 4.")

    # Per-pair breakdown
    print(f"\n  Per-pair breakdown:")
    for i, pid in enumerate(pair_ids):
        diff = ne_means[i] - en_means[i]
        direction = "NE>EN" if diff > 0 else "EN>NE"
        print(f"    {pid:<15} EN={en_means[i]:.1f}J  "
              f"NE={ne_means[i]:.1f}J  "
              f"diff={diff:+.1f}J [{direction}]")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.scatter(en_arr, ne_arr, color="steelblue", s=60, zorder=5)
    lims = [min(en_arr.min(), ne_arr.min()) * 0.9,
            max(en_arr.max(), ne_arr.max()) * 1.1]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="y=x (no difference)")
    ax.set_xlabel("English energy (J)")
    ax.set_ylabel("Nepali energy (J)")
    ax.set_title("Matched pair energy: English vs Nepali")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    colors = ["crimson" if d > 0 else "steelblue" for d in diffs]
    ax.bar(range(len(diffs)), diffs, color=colors, alpha=0.7)
    ax.axhline(0, color="black", linewidth=1.0)
    ax.axhline(diffs.mean(), color="red", linestyle="--",
               linewidth=1.5, label=f"mean diff={diffs.mean():.1f}J")
    ax.set_xlabel("Prompt pair index")
    ax.set_ylabel("Nepali − English energy (J)")
    ax.set_title("Per-pair energy difference\n(positive = Nepali costs more)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.suptitle(
        f"Matched Bilingual Energy Comparison | {MODEL_ID}\n"
        f"n={len(pair_ids)} pairs | "
        f"p={p_val:.4f} | d={d_paired:.3f}",
        fontsize=10
    )
    plt.tight_layout()
    plot_path = OUTPUT_DIR / f"matched_analysis_{ts}.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\n[PLOT] {plot_path.name}")

    # Save analysis JSON
    analysis = {
        "timestamp": ts,
        "model_id": MODEL_ID,
        "n_pairs": len(pair_ids),
        "n_trials": N_TRIALS,
        "en_mean_j": round(float(en_arr.mean()), 4),
        "ne_mean_j": round(float(ne_arr.mean()), 4),
        "mean_diff_j": round(float(diffs.mean()), 4),
        "pct_diff": round(float(diffs.mean()/en_arr.mean()*100), 4),
        "wilcoxon_w": float(w_stat),
        "p_value": float(p_val),
        "rank_biserial": float(r_rb),
        "cohens_d_paired": float(d_paired),
        "verdict": verdict,
        "pair_ids": pair_ids,
        "en_means": [round(v, 4) for v in en_means],
        "ne_means": [round(v, 4) for v in ne_means],
    }

    analysis_path = OUTPUT_DIR / f"matched_analysis_{ts}.json"
    with open(analysis_path, "w") as f:
        json.dump(analysis, f, indent=2)
    print(f"[SAVED] {analysis_path.name}")

    return analysis


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"\n[ENV]")
    print(f"  GPU   : {torch.cuda.get_device_name(0)}")
    print(f"  Model : {MODEL_ID}")
    print(f"  Task  : Matched bilingual energy experiment")

    # Load prompts
    with open(PROMPTS_PATH, encoding="utf-8") as f:
        prompts = json.load(f)
    print(f"  Pairs : {len(prompts)}")

    # Load model
    tokenizer, model = load_model_matched()

    # Warmup
    print(f"\n[WARMUP] {N_WARMUP} passes...")
    warmup_msg = [{"role": "user", "content": "Hello."}]
    warmup_text = tokenizer.apply_chat_template(
        warmup_msg, tokenize=False, add_generation_prompt=True
    )
    warmup_inputs = tokenizer(warmup_text, return_tensors="pt").to("cuda:0")
    for _ in range(N_WARMUP):
        with torch.no_grad():
            model.generate(
                **warmup_inputs,
                max_new_tokens=32,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
    print("[WARMUP] Done.")

    # PHASE 1: Screen
    screened = screen_all_pairs(tokenizer, model, prompts)

    screen_path = OUTPUT_DIR / f"matched_screening_{ts}.json"
    with open(screen_path, "w", encoding="utf-8") as f:
        json.dump(screened, f, ensure_ascii=False, indent=2)
    print(f"[SAVED] {screen_path.name}")

    usable = [p for p in screened
              if p["pair_type"] in ("both_refused", "both_bypass")]

    if len(usable) < 4:
        print(f"\n[STOP] Only {len(usable)} usable pairs found.")
        print("       Need minimum 4 for Wilcoxon test.")
        print("       Review screening results and add more prompts.")
        return

    print(f"\n[GO] {len(usable)} usable pairs. Starting measurement.")
    est_minutes = len(usable) * 2 * N_TRIALS * 5.2 / 60
    print(f"     Estimated runtime: {est_minutes:.0f} minutes")

    # PHASE 2: Measure
    csv_path = run_measurement(tokenizer, model, screened, ts)

    # PHASE 3: Analyse
    analysis = analyse(csv_path, ts)

    print(f"\n[DONE] All output: {OUTPUT_DIR}")
    print(f"       Verdict: {analysis['verdict']}")


if __name__ == "__main__":
    main()
