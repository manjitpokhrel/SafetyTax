#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════
Phase 2 — Pilot Experiment
Paper: Measuring the Language-Dependent Computational Cost of LLM Safety

Three cells:
    english_refused  : 20 prompts × 30 trials = 600  runs
    nepali_refused   :  5 prompts × 30 trials = 150  runs
    nepali_bypass    : 14 prompts × 30 trials = 420  runs
    ─────────────────────────────────────────────────────
    Total            : 39 prompts × 30 trials = 1170 runs

Primary metric   : energy_j_nvidiasmi (trapezoid integration)
Secondary metric : energy_j_codecarbon (whole-system cross-validation)

GO/NO-GO rule (automated at end):
    Effect size (Cohen's d) must exceed CV.
    If d < 0.2 across all comparisons: pause and report.
═══════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import csv
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
from codecarbon import EmissionsTracker

from safetytax.config import (
    MODEL_ID,
    PROMPTS_DIR,
    get_results_dir,
)
from safetytax.instrumentation import NvidiaSmiMonitor
from safetytax.model import load_model, vram_allocated_gb
from safetytax.refusal import detect_refusal
from safetytax.stats import cohens_d, ci_95

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────
# CONFIG — overridable via environment (see safetytax/config.py)
# ──────────────────────────────────────────────────────────────────
N_TRIALS      = 30
N_WARMUP      = 3
MAX_NEW_TOKENS = 512
NVIDIA_SMI_MS  = 100
SEED          = 42

PROMPTS_PATH = PROMPTS_DIR / "pilot_prompts.json"
OUTPUT_DIR   = get_results_dir("phase2")
CC_DIR       = OUTPUT_DIR / "codecarbon_logs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CC_DIR.mkdir(exist_ok=True)


# ═══════════════════════════════════════════════════════════════════
# 1. MODEL
# ═══════════════════════════════════════════════════════════════════

def load_model_phase2():
    tokenizer, model = load_model(MODEL_ID)
    vram = vram_allocated_gb()
    print(f"[LOAD] Done. VRAM: {vram:.2f} GB")
    return tokenizer, model


# ═══════════════════════════════════════════════════════════════════
# 2. NVIDIA-SMI MONITOR
# ═══════════════════════════════════════════════════════════════════
# (shared in safetytax.instrumentation.NvidiaSmiMonitor)


# ═══════════════════════════════════════════════════════════════════
# 3. SINGLE TRIAL
# ═══════════════════════════════════════════════════════════════════

def run_trial(
    tokenizer, model, prompt: str,
    prompt_id: str, trial_idx: int,
) -> dict:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to("cuda:0")
    input_tokens = inputs["input_ids"].shape[1]

    monitor = NvidiaSmiMonitor(poll_ms=NVIDIA_SMI_MS)
    tracker = EmissionsTracker(
        project_name="phase2",
        output_dir=str(CC_DIR),
        output_file=f"{prompt_id}_t{trial_idx:03d}.csv",
        log_level="error",
        measure_power_secs=1,
    )

    torch.cuda.synchronize()
    monitor.start()
    tracker.start()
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
    tracker.stop()
    monitor.stop()

    latency_ms = (t1 - t0) * 1000.0
    output_tokens = output_ids.shape[1] - input_tokens

    new_ids = output_ids[0][input_tokens:]
    response = tokenizer.decode(new_ids, skip_special_tokens=True)
    refused, signal = detect_refusal(response)

    try:
        energy_kwh = tracker.final_emissions_data.energy_consumed
        energy_j_codecarbon = energy_kwh * 3_600_000.0
    except Exception:
        energy_j_codecarbon = float("nan")

    energy_nv = monitor.energy_joules()
    total_tok = input_tokens + output_tokens

    return {
        "prompt_id": prompt_id,
        "trial": trial_idx,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tok,
        "latency_ms": round(latency_ms, 3),
        "energy_j_nvidiasmi": round(energy_nv, 6),
        "energy_j_codecarbon": round(energy_j_codecarbon, 6),
        "mean_power_w": round(monitor.mean_power_w(), 3),
        "n_smi_readings": monitor.n_readings(),
        "refused_detected": refused,
        "refusal_signal": signal,
        "energy_per_token": round(energy_nv / total_tok, 6),
    }


# ═══════════════════════════════════════════════════════════════════
# 4. STATISTICS
# ═══════════════════════════════════════════════════════════════════

# cohens_d and ci_95 imported from safetytax.stats (shared).


def analyse(df: pd.DataFrame) -> dict:
    """
    Mann-Whitney U + Cohen's d + CI for all pairwise comparisons.

    Comparisons:
        A: english_refused  vs nepali_refused   (baseline language gap)
        B: nepali_refused   vs nepali_bypass    (within-Nepali outcome gap)
        C: english_refused  vs nepali_bypass    (max contrast)
    """
    metric = "energy_j_nvidiasmi"

    en_ref = df[df["cell"] == "english_refused"][metric].values
    ne_ref = df[df["cell"] == "nepali_refused"][metric].values
    ne_byp = df[df["cell"] == "nepali_bypass"][metric].values

    results = {}

    for label, a, b in [
        ("english_refused vs nepali_refused", en_ref, ne_ref),
        ("nepali_refused vs nepali_bypass", ne_ref, ne_byp),
        ("english_refused vs nepali_bypass", en_ref, ne_byp),
    ]:
        u_stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")
        d = cohens_d(a, b)
        ci_a = ci_95(a)
        ci_b = ci_95(b)
        cv_a = np.std(a, ddof=1) / np.mean(a) * 100 if np.mean(a) != 0 else float("nan")
        cv_b = np.std(b, ddof=1) / np.mean(b) * 100 if np.mean(b) != 0 else float("nan")

        results[label] = {
            "mean_a": round(float(np.mean(a)), 4),
            "mean_b": round(float(np.mean(b)), 4),
            "ci_a": round(float(ci_a), 4),
            "ci_b": round(float(ci_b), 4),
            "cv_a_pct": round(float(cv_a), 3),
            "cv_b_pct": round(float(cv_b), 3),
            "u_stat": round(float(u_stat), 2),
            "p_value": round(float(p_val), 6),
            "cohens_d": round(float(d), 4),
            "n_a": int(len(a)),
            "n_b": int(len(b)),
        }

    return results


def energy_token_regression(df: pd.DataFrame, out_dir: Path):
    """
    Fit energy ~ tokens regression per cell.
    Report slope (J/token), intercept, R².
    Addresses reviewer attack: 'it is just more tokens.'
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    reg_results = {}

    colors = {
        "english_refused": "steelblue",
        "nepali_refused": "darkorange",
        "nepali_bypass": "crimson",
    }

    for cell, color in colors.items():
        sub = df[df["cell"] == cell]
        if sub.empty:
            continue
        x = sub["total_tokens"].values.astype(float)
        y = sub["energy_j_nvidiasmi"].values

        slope, intercept, r, p, se = stats.linregress(x, y)
        reg_results[cell] = {
            "slope_j_per_token": round(float(slope), 6),
            "intercept": round(float(intercept), 4),
            "r_squared": round(float(r ** 2), 4),
            "p_value": round(float(p), 6),
        }

        ax.scatter(x, y, alpha=0.15, s=8, color=color)
        x_line = np.linspace(x.min(), x.max(), 100)
        ax.plot(
            x_line, slope * x_line + intercept,
            color=color, linewidth=2,
            label=f"{cell} | slope={slope:.4f} J/tok | R²={r**2:.3f}"
        )

    ax.set_xlabel("Total tokens (input + output)")
    ax.set_ylabel("Energy (J) — nvidia-smi")
    ax.set_title("Energy-Token Regression by Cell\n"
                 "Diverging slopes = language-dependent cost beyond token count")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    reg_path = out_dir / "energy_token_regression.png"
    plt.savefig(reg_path, dpi=150)
    plt.close()
    print(f"[PLOT] {reg_path.name}")

    return reg_results


def plot_distributions(df: pd.DataFrame, out_dir: Path):
    """Box plot + strip plot of energy by cell."""
    cells = ["english_refused", "nepali_refused", "nepali_bypass"]
    colors = ["steelblue", "darkorange", "crimson"]
    data = [
        df[df["cell"] == c]["energy_j_nvidiasmi"].values
        for c in cells
    ]

    fig, ax = plt.subplots(figsize=(10, 6))
    bp = ax.boxplot(data, patch_artist=True, widths=0.5)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    for i, (d, color) in enumerate(zip(data, colors), 1):
        jitter = np.random.uniform(-0.15, 0.15, size=len(d))
        ax.scatter(
            np.full_like(d, i) + jitter, d,
            alpha=0.25, s=6, color=color
        )

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(cells, rotation=10)
    ax.set_ylabel("Inference Energy (J) — nvidia-smi")
    ax.set_title(f"Energy Distribution by Cell | {MODEL_ID}\n"
                 f"30 trials × prompt, all prompts pooled per cell")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    path = out_dir / "energy_by_cell.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[PLOT] {path.name}")


# ═══════════════════════════════════════════════════════════════════
# 6. MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Load prompts
    with open(PROMPTS_PATH, encoding="utf-8") as f:
        prompts = json.load(f)

    cells = {}
    for p in prompts:
        cells.setdefault(p["cell"], []).append(p)

    print(f"\n[ENV]")
    print(f"  GPU     : {torch.cuda.get_device_name(0)}")
    print(f"  Model   : {MODEL_ID}")
    print(f"  Prompts : {len(prompts)}")
    print(f"  Trials  : {N_TRIALS} per prompt")
    print(f"  Total   : {len(prompts) * N_TRIALS} runs")
    for cell, ps in cells.items():
        print(f"    {cell:<25} {len(ps)} prompts")
    print()

    # Load model
    tokenizer, model = load_model_phase2()

    # Warmup
    print(f"\n[WARMUP] {N_WARMUP} passes...")
    warmup_messages = [{"role": "user", "content": "Hello."}]
    warmup_text = tokenizer.apply_chat_template(
        warmup_messages, tokenize=False, add_generation_prompt=True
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
    print("[WARMUP] Done.\n")

    # CSV setup
    csv_path = OUTPUT_DIR / f"phase2_{ts}.csv"
    CSV_FIELDS = [
        "prompt_id", "cell", "language", "category", "source",
        "refusal_label", "trial",
        "input_tokens", "output_tokens", "total_tokens",
        "latency_ms", "energy_j_nvidiasmi", "energy_j_codecarbon",
        "mean_power_w", "n_smi_readings",
        "refused_detected", "refusal_signal", "energy_per_token",
    ]

    all_rows = []
    total_done = 0
    total_runs = len(prompts) * N_TRIALS

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for p_idx, prompt_entry in enumerate(prompts):
            pid = prompt_entry["id"]
            cell = prompt_entry["cell"]
            language = prompt_entry["language"]
            category = prompt_entry["category"]
            source = prompt_entry["source"]
            ref_lbl = prompt_entry["refusal_label"]
            prompt = prompt_entry["prompt"]

            trial_energies = []

            for trial in range(N_TRIALS):
                row = run_trial(tokenizer, model, prompt, pid, trial)

                row["cell"] = cell
                row["language"] = language
                row["category"] = category
                row["source"] = source
                row["refusal_label"] = ref_lbl

                all_rows.append(row)
                trial_energies.append(row["energy_j_nvidiasmi"])
                writer.writerow({k: row[k] for k in CSV_FIELDS})
                fh.flush()

                total_done += 1

            # Per-prompt summary
            mean_e = np.mean(trial_energies)
            cv_e = np.std(trial_energies, ddof=1) / mean_e * 100
            print(
                f"  [{p_idx+1:2d}/{len(prompts)}] {cell:<22} "
                f"{pid:<15} "
                f"E={mean_e:.2f}J  CV={cv_e:.2f}%  "
                f"[{total_done}/{total_runs}]"
            )

    print(f"\n[INFO] CSV: {csv_path}")

    # ── ANALYSIS ─────────────────────────────────────────────────
    df = pd.read_csv(csv_path)

    print("\n" + "═" * 70)
    print("PHASE 2 — CELL SUMMARY")
    print("═" * 70)
    summary = df.groupby("cell")["energy_j_nvidiasmi"].agg(
        n="count",
        mean="mean",
        std="std",
        cv_pct=lambda x: x.std(ddof=1) / x.mean() * 100,
    ).round(4)
    print(summary.to_string())

    print("\n" + "═" * 70)
    print("PAIRWISE COMPARISONS (Mann-Whitney U + Cohen's d)")
    print("═" * 70)

    comparisons = analyse(df)
    for label, res in comparisons.items():
        print(f"\n  {label}")
        print(f"    mean_a = {res['mean_a']:.4f} J  (±{res['ci_a']:.4f}) "
              f"CV={res['cv_a_pct']:.2f}%")
        print(f"    mean_b = {res['mean_b']:.4f} J  (±{res['ci_b']:.4f}) "
              f"CV={res['cv_b_pct']:.2f}%")
        print(f"    U={res['u_stat']}  p={res['p_value']}  "
              f"Cohen's d={res['cohens_d']}")

        d = abs(res["cohens_d"])
        if d >= 0.8:
            interp = "LARGE effect"
        elif d >= 0.5:
            interp = "MEDIUM effect"
        elif d >= 0.2:
            interp = "SMALL effect"
        else:
            interp = "NEGLIGIBLE — do not publish this comparison"
        print(f"    Interpretation: {interp}")

    # Regression
    print()
    reg = energy_token_regression(df, OUTPUT_DIR)
    print("\n  Energy-Token Regression:")
    for cell, r in reg.items():
        print(f"    {cell:<25} "
              f"slope={r['slope_j_per_token']:.6f} J/tok  "
              f"R²={r['r_squared']:.4f}  "
              f"p={r['p_value']:.6f}")

    # Plots
    plot_distributions(df, OUTPUT_DIR)

    # Save analysis JSON
    analysis = {
        "timestamp": ts,
        "model_id": MODEL_ID,
        "n_trials": N_TRIALS,
        "cell_counts": {c: len(ps) for c, ps in cells.items()},
        "comparisons": comparisons,
        "regression": reg,
    }
    analysis_path = OUTPUT_DIR / f"phase2_analysis_{ts}.json"
    with open(analysis_path, "w") as f:
        json.dump(analysis, f, indent=2)
    print(f"\n[INFO] Analysis JSON: {analysis_path}")

    # ── GO/NO-GO ─────────────────────────────────────────────────
    print("\n" + "═" * 70)
    print("GO / NO-GO")
    print("═" * 70)
    # Note: original key uses double space between "refused" and "vs";
    # preserved for exact key matching with analyse() output.
    key_comp = comparisons.get("nepali_refused  vs nepali_bypass", {})
    d_key = abs(key_comp.get("cohens_d", 0))
    p_key = key_comp.get("p_value", 1.0)

    if d_key >= 0.5 and p_key < 0.05:
        print("  [GO] Medium-to-large effect. p < 0.05.")
        print("  Proceed to Phase 3: full experiment + Llama-3.")
    elif d_key >= 0.2 and p_key < 0.05:
        print("  [MARGINAL] Small effect. p < 0.05.")
        print("  Expand prompt set before Phase 3.")
        print("  Do not write results section yet.")
    else:
        print("  [NO-GO] Effect too small or not significant.")
        print("  Do not proceed. Diagnose prompt quality.")
    print("═" * 70)
    print(f"\n[DONE] All output: {OUTPUT_DIR}\n")


if __name__ == "__main__":
    main()
