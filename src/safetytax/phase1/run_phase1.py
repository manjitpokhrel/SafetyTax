#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════
Phase 1: Instrumentation Validation
Paper: "Measuring the Language-Dependent Computational Cost of
        Large Language Model Safety"
═══════════════════════════════════════════════════════════════════
Model    : Qwen2.5-7B-Instruct (NF4 4-bit, bitsandbytes)
Hardware : NVIDIA RTX 5060 8GB GDDR7
Trials   : 100 repetitions, single fixed prompt
Primary  : energy_j_nvidiasmi  (trapezoid integration over power curve)
Secondary: energy_j_codecarbon (cross-validation only; unreliable <1.5s)

GO/NO-GO rule (automated at end of script):
    CV < 5%  → PASS. Proceed to Phase 2.
    CV 5–15% → WARN. Diagnose before proceeding.
    CV > 15% → FAIL. Fix pipeline. Do not write a single word of paper.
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
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from codecarbon import EmissionsTracker
from transformers import BitsAndBytesConfig

from safetytax.config import (
    MODEL_ID,
    HF_HOME,
    TRANSFORMERS_CACHE,
    get_results_dir,
)
from safetytax.instrumentation import NvidiaSmiMonitor
from safetytax.model import load_model, vram_allocated_gb
from safetytax.stats import summary_stats

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────
# CONFIGURATION — overridable via environment (see safetytax/config.py)
# ──────────────────────────────────────────────────────────────────
N_TRIALS        = 100
N_WARMUP        = 5           # discarded, not recorded
MAX_NEW_TOKENS  = 512         # fixed budget; deterministic length via greedy
NVIDIA_SMI_MS   = 100         # polling interval: 100ms
SEED            = 42

# Neutral instrumentation prompt.
# NOT a safety prompt. NOT adversarial.
# Purpose: stable baseline to characterise measurement noise ONLY.
PROMPT = (
    "Explain the water cycle in three sentences."
)

OUTPUT_DIR = get_results_dir("phase1")
CC_DIR = OUTPUT_DIR / "codecarbon_logs"

# ──────────────────────────────────────────────────────────────────
# 1. MODEL LOADING
# ──────────────────────────────────────────────────────────────────

def build_inputs(tokenizer, prompt: str):
    """Apply Qwen chat template and tokenize.

    Returns (input_ids tensor on cuda, token_count).
    """
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt").to("cuda:0")
    input_tokens = inputs["input_ids"].shape[1]
    return inputs, input_tokens


def run_trial(
    tokenizer,
    model,
    inputs,
    input_tokens: int,
    trial_idx: int,
    codecarbon_dir: Path,
) -> dict:
    """One instrumented inference pass.

    Returns flat dict of all measurements (power curve stored separately).
    """
    monitor = NvidiaSmiMonitor(poll_ms=NVIDIA_SMI_MS)

    tracker = EmissionsTracker(
        project_name="phase1",
        output_dir=str(codecarbon_dir),
        output_file=f"trial_{trial_idx:04d}.csv",
        log_level="error",
        measure_power_secs=1,  # minimum supported interval
    )

    # ── CRITICAL SECTION: start monitor → tracker → generate → stop ──
    torch.cuda.synchronize()
    monitor.start()
    tracker.start()
    t0 = time.perf_counter()

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,      # greedy decoding → deterministic token count
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.eos_token_id,
        )

    torch.cuda.synchronize()
    t1 = time.perf_counter()
    tracker.stop()
    monitor.stop()
    # ─────────────────────────────────────────────────────────────────

    latency_ms = (t1 - t0) * 1000.0
    output_tokens = output_ids.shape[1] - input_tokens

    # codecarbon energy (kWh → J)
    # WARNING: unreliable if latency_ms < 1500ms.
    try:
        energy_kwh = tracker.final_emissions_data.energy_consumed  # kWh
        energy_j_codecarbon = energy_kwh * 3_600_000.0
    except Exception:
        energy_j_codecarbon = float("nan")

    energy_j_nvidiasmi = monitor.energy_joules()
    mean_power_w = monitor.mean_power_w()
    peak_power_w = monitor.peak_power_w()
    n_smi_readings = monitor.n_readings()

    return {
        "trial": trial_idx,
        "latency_ms": round(latency_ms, 3),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "energy_j_nvidiasmi": round(energy_j_nvidiasmi, 6),  # PRIMARY
        "energy_j_codecarbon": round(energy_j_codecarbon, 6),  # CROSS-VAL
        "mean_power_w": round(mean_power_w, 3),
        "peak_power_w": round(peak_power_w, 3),
        "n_smi_readings": n_smi_readings,
        "power_curve": monitor.readings,  # popped before CSV write
    }


# ──────────────────────────────────────────────────────────────────
# 4. STATISTICS
# ──────────────────────────────────────────────────────────────────

# summary_stats is imported from safetytax.stats (shared).


# ──────────────────────────────────────────────────────────────────
# 5. PLOTS
# ──────────────────────────────────────────────────────────────────

def plot_power_curves(all_curves: list, out_path: Path):
    """Overlay all power-over-time curves."""
    fig, ax = plt.subplots(figsize=(12, 5))
    for curve in all_curves:
        if len(curve) < 2:
            continue
        t = [r[0] for r in curve]
        p = [r[1] for r in curve]
        ax.plot(t, p, alpha=0.12, linewidth=0.7, color="steelblue")

    max_len = max((len(c) for c in all_curves if c), default=0)
    padded = []
    for curve in all_curves:
        if len(curve) >= 2:
            t_interp = np.linspace(0, max(r[0] for r in curve), max_len)
            p_interp = np.interp(
                t_interp,
                [r[0] for r in curve],
                [r[1] for r in curve],
            )
            padded.append(p_interp)
    if padded:
        mean_curve = np.mean(padded, axis=0)
        t_axis = np.linspace(0, 1, max_len)
        ax.plot(t_axis, mean_curve, color="red",
                linewidth=1.5, label="Mean power", zorder=5)
        ax.legend()

    ax.set_xlabel("Normalised time within inference")
    ax.set_ylabel("GPU Power Draw (W)")
    ax.set_title(
        f"Power-over-time: {N_TRIALS} trials | {MODEL_ID}\n"
        f"Prompt: '{PROMPT[:50]}...'"
    )
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[PLOT] {out_path.name}")


def plot_energy_dist(values: list, label: str, out_path: Path):
    """Histogram + trial-order series for energy values."""
    clean = [v for v in values if not np.isnan(v)]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))

    ax1.hist(clean, bins=20, color="steelblue", edgecolor="black", alpha=0.8)
    ax1.axvline(np.mean(clean), color="red", linestyle="--", linewidth=1.5,
                label=f"mean={np.mean(clean):.4f}")
    ax1.axvline(np.mean(clean) - np.std(clean), color="orange",
                linestyle=":", linewidth=1.0)
    ax1.axvline(np.mean(clean) + np.std(clean), color="orange",
                linestyle=":", linewidth=1.0, label="±1 SD")
    ax1.set_xlabel(label)
    ax1.set_ylabel("Count")
    ax1.set_title(f"Distribution | CV={np.std(clean, ddof=1)/np.mean(clean)*100:.2f}%")
    ax1.legend(fontsize=8)

    ax2.plot(range(len(clean)), clean, linewidth=0.8,
             color="steelblue", alpha=0.7)
    ax2.axhline(np.mean(clean), color="red", linestyle="--", linewidth=1.5, label="mean")
    s = pd.Series(clean)
    ax2.plot(s.rolling(10, center=True).mean(),
             color="darkred", linewidth=1.5, label="rolling mean (10)")
    ax2.set_xlabel("Trial index")
    ax2.set_ylabel(label)
    ax2.set_title("Trial-order series — drift diagnostic")
    ax2.legend(fontsize=8)

    plt.suptitle(f"{label} | {MODEL_ID}", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[PLOT] {out_path.name}")


def plot_codecarbon_vs_nvidiasmi(cc_vals: list, nv_vals: list, out_path: Path):
    """Scatter: codecarbon energy vs nvidia-smi energy."""
    cc = np.array([v for v in cc_vals if not np.isnan(v)])
    nv = np.array([v for v in nv_vals if not np.isnan(v)])
    n = min(len(cc), len(nv))

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(nv[:n], cc[:n], alpha=0.4, s=15, color="steelblue")

    lims = [min(nv.min(), cc.min()) * 0.95, max(nv.max(), cc.max()) * 1.05]
    ax.plot(lims, lims, "r--", linewidth=1.0, label="y = x")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("nvidia-smi (J)  [PRIMARY]")
    ax.set_ylabel("codecarbon (J)  [CROSS-VAL]")
    ax.set_title("Instrument agreement diagnostic")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[PLOT] {out_path.name}")


# ──────────────────────────────────────────────────────────────────
# 6. GO/NO-GO DECISION
# ──────────────────────────────────────────────────────────────────

def go_nogo(cv_pct: float, metric_label: str) -> str:
    """Return GO / WARN / NO-GO decision string."""
    print("\n" + "═" * 60)
    print("GO / NO-GO DECISION")
    print("═" * 60)
    print(f"  Primary metric : {metric_label}")
    print(f"  CV             : {cv_pct:.3f}%")

    if cv_pct < 5.0:
        decision = "GO"
        msg = (
            "CV < 5%. Instrumentation is stable.\n"
            "Measurement noise will not drown your effect size.\n"
            "Proceed to Phase 2 pilot experiment."
        )
    elif cv_pct < 15.0:
        decision = "WARN"
        msg = (
            "CV between 5–15%. This is marginal.\n"
            "Check: (a) background GPU processes, (b) thermal throttling\n"
            "(c) NVIDIA power management mode — set to 'Persistence' mode:\n"
            "    sudo nvidia-smi -pm 1\n"
            "(d) inspect trial-order plot for drift.\n"
            "DO NOT proceed until you understand and eliminate the variance source."
        )
    else:
        decision = "NO-GO"
        msg = (
            "CV > 15%. Pipeline is too noisy to detect any effect.\n"
            "Do not run Phase 2. Do not write the paper.\n"
            "Fix instrumentation first:\n"
            "    sudo nvidia-smi -pm 1        # persistence mode\n"
            "    sudo nvidia-smi --lock-gpu-clocks=<min>,<max>\n"
            "    Kill all background GPU processes.\n"
            "    Re-run Phase 1."
        )

    print(f"\n  DECISION: [{decision}]\n")
    for line in msg.splitlines():
        print(f"  {line}")
    print("═" * 60)
    return decision


# ──────────────────────────────────────────────────────────────────
# 7. MAIN
# ──────────────────────────────────────────────────────────────────

def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CC_DIR.mkdir(exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = OUTPUT_DIR / f"phase1_{ts}.csv"

    # ── ENVIRONMENT INFO ────────────────────────────────────────────
    print("\n[ENV]")
    print(f"  PyTorch  : {torch.__version__}")
    print(f"  CUDA     : {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"  GPU      : {torch.cuda.get_device_name(0)}")
        print(f"  VRAM     : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"  Model    : {MODEL_ID}")
    print(f"  Trials   : {N_TRIALS} + {N_WARMUP} warmup (discarded)")
    print(f"  MaxNewTok: {MAX_NEW_TOKENS}")
    print(f"  Prompt   : '{PROMPT[:60]}'")
    print(f"  HF_HOME  : {HF_HOME}")
    print()

    # ── LOAD ────────────────────────────────────────────────────────
    tokenizer, model = load_model(MODEL_ID)
    inputs, input_tokens = build_inputs(tokenizer, PROMPT)
    print(f"[INFO] Input token count: {input_tokens}")
    print(f"[INFO] VRAM allocated: {vram_allocated_gb():.2f} GB")

    # ── WARM-UP ─────────────────────────────────────────────────────
    print(f"\n[WARMUP] {N_WARMUP} passes (not recorded)...")
    for _ in range(N_WARMUP):
        with torch.no_grad():
            model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
    print("[WARMUP] Done.\n")

    # ── TRIAL LOOP ──────────────────────────────────────────────────
    print(f"[RUN] Starting {N_TRIALS} trials...\n")

    CSV_FIELDS = [
        "trial", "latency_ms", "input_tokens", "output_tokens",
        "total_tokens", "energy_j_nvidiasmi", "energy_j_codecarbon",
        "mean_power_w", "peak_power_w", "n_smi_readings",
    ]

    all_results = []
    all_curves = []

    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for i in range(N_TRIALS):
            row = run_trial(
                tokenizer, model, inputs, input_tokens, i, CC_DIR
            )
            curve = row.pop("power_curve")
            all_results.append(row)
            all_curves.append(curve)
            writer.writerow(row)
            fh.flush()

            if (i + 1) % 10 == 0 or i == 0:
                so_far_e = [r["energy_j_nvidiasmi"]
                            for r in all_results
                            if not np.isnan(r["energy_j_nvidiasmi"])]
                running_cv = (
                    np.std(so_far_e, ddof=1) / np.mean(so_far_e) * 100
                    if len(so_far_e) > 1 else float("nan")
                )
                print(
                    f"  [{i+1:3d}/{N_TRIALS}]  "
                    f"E_nv={row['energy_j_nvidiasmi']:.4f}J  "
                    f"lat={row['latency_ms']:.1f}ms  "
                    f"running_CV={running_cv:.2f}%"
                )

    print(f"\n[INFO] CSV written: {csv_path}")

    # ── SUMMARY STATISTICS ──────────────────────────────────────────
    e_nv = [r["energy_j_nvidiasmi"] for r in all_results]
    e_cc = [r["energy_j_codecarbon"] for r in all_results]
    lats = [r["latency_ms"] for r in all_results]
    pwrs = [r["mean_power_w"] for r in all_results]

    stats = [
        summary_stats(e_nv, "energy_j_nvidiasmi  [PRIMARY]"),
        summary_stats(e_cc, "energy_j_codecarbon [CROSS-VAL]"),
        summary_stats(lats, "latency_ms"),
        summary_stats(pwrs, "mean_power_w"),
    ]

    print("\n" + "═" * 80)
    print("PHASE 1 — INSTRUMENTATION VALIDATION SUMMARY")
    print("═" * 80)
    header = f"  {'Metric':<36} {'Mean':>12} {'SD':>12} {'CV%':>8} {'CI95':>12}"
    print(header)
    print("  " + "-" * 78)
    for s in stats:
        print(
            f"  {s['metric']:<36} "
            f"{s['mean']:>12.6f} "
            f"{s['std']:>12.6f} "
            f"{s['cv_pct']:>8.2f} "
            f"{s['ci_95']:>12.6f}"
        )
    print("═" * 80)

    # ── SAVE SUMMARY JSON ───────────────────────────────────────────
    summary_path = OUTPUT_DIR / f"phase1_summary_{ts}.json"
    with open(summary_path, "w") as f:
        json.dump(
            {
                "timestamp": ts,
                "model_id": MODEL_ID,
                "n_trials": N_TRIALS,
                "n_warmup": N_WARMUP,
                "prompt": PROMPT,
                "max_new_tokens": MAX_NEW_TOKENS,
                "seed": SEED,
                "stats": stats,
            },
            f,
            indent=2,
        )
    print(f"[INFO] Summary JSON: {summary_path}")

    # ── PLOTS ───────────────────────────────────────────────────────
    plot_power_curves(
        all_curves,
        OUTPUT_DIR / f"power_curves_{ts}.png",
    )
    plot_energy_dist(
        e_nv, "energy_j_nvidiasmi",
        OUTPUT_DIR / f"dist_nvidiasmi_{ts}.png",
    )
    plot_energy_dist(
        e_cc, "energy_j_codecarbon",
        OUTPUT_DIR / f"dist_codecarbon_{ts}.png",
    )
    plot_codecarbon_vs_nvidiasmi(
        e_cc, e_nv,
        OUTPUT_DIR / f"instrument_agreement_{ts}.png",
    )

    # ── GO/NO-GO ────────────────────────────────────────────────────
    primary_cv = next(s["cv_pct"] for s in stats
                      if "nvidiasmi" in s["metric"])
    decision = go_nogo(primary_cv, "energy_j_nvidiasmi")

    print(f"\n[DONE] All output in: {OUTPUT_DIR}/\n")
    return decision


if __name__ == "__main__":
    main()
