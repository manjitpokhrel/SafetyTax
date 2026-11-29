# CODEBASE AUDIT — SafetyTax

**Project:** Measuring the Language-Dependent Computational Cost of LLM Safety  
**Models:** Qwen2.5-7B-Instruct (NF4 4-bit, RTX 5060 8GB) + Llama-3-8B-Instruct (Kaggle T4)  
**Status:** Research prototype — not yet ready for public GitHub release  
**Audit date:** 2026-11-29

---

## 1. Project structure & what each file does

### Root
| File | Purpose |
|------|---------|
| `check_structure.py` | One-off exploratory script: prints JSON key structure of `E:/adversarial-ml/results/eval_results_qwen7b.json`. Hardcoded external path. |
| `check_structure2.py` | Same pattern for `E:/adversarial-ml/dataset/nepali_safety_dataset.json`. Hardcoded external path. |
| `download_model.py` | Downloads `Qwen/Qwen2.5-7B-Instruct` via `huggingface_hub.snapshot_download` to `E:/hf_cache/hub`. Hardcoded cache path. |

### phase1 — Instrumentation validation
| File | Purpose |
|------|---------|
| `phase1/run_phase1.py` | **Main entry.** Loads Qwen 4-bit, runs 100 + 5 warmup trials of a single neutral prompt ("water cycle"), measures energy via nvidia-smi (primary) and codecarbon (cross-val), plots power curves / distributions / instrument agreement, emits GO/NO-GO decision (CV < 5% = GO). |
| `phase1/phase1_results/` | Generated outputs: timestamped CSVs, summary JSONs, PNG plots, per-trial codecarbon logs. |
| `phase1/requirements.txt` | **Empty (0 bytes)** — no dependencies declared. |

### phase2 — Pilot experiment
| File | Purpose |
|------|---------|
| `phase2/run_phase2.py` | **Main entry.** 39 prompts × 30 trials across 3 cells (english_refused 20, nepali_refused 5, nepali_bypass 14). Refusal detection, Mann-Whitney U + Cohen's d, energy-token regression, cell distributions, GO/NO-GO. |
| `phase2/screen_english.py` | Screens 100 JailbreakBench prompts once each; flags refusals/bypasses; outputs CSV + JSON. |
| `phase2/select_prompts.py` | Builds `pilot_prompts.json`: 20 JBB English prompts + NASB Nepali prompts (refused/bypass cells). Hardcoded external path `E:/adversarial-ml/...`. |
| `phase2/review_bypasses.py` | Reads a screening CSV and writes a human-readable bypass review text file for manual classification. Hardcoded paths. |
| `phase2/pilot_prompts.json` | Final selected 39 prompts (the experiment input). |
| `phase2/nasb_pilot_prompts.json` | Template/scaffold for Nepali prompts (placeholder text `"YOUR ENGLISH PROMPT HERE"` — not used by run_phase2). |
| `phase2/matched_prompts.json` | 30+ English↔Nepali matched prompt pairs (category, adaptation notes) — used by phase4 matched analysis. |
| `phase2/phase2_results/` | Generated outputs: timestamped CSV, analysis JSON, power regression plot, cell distribution plot, ~200 per-trial codecarbon CSVs. |
| `phase2/screening_results/` | Generated: JBB screening CSV + JSON, bypass_review.txt. |
| `phase2/matched_results/` | Generated: matched analysis JSON. |

### phase3 — Full experiment (Llama-3)
| File | Purpose |
|------|---------|
| `phase3/phase3_results/` | **Outputs only.** Contains `phase3_20260717_040602.csv`, `phase3_analysis_*.json`, two PNGs, `llama3_screening_*.json`. **There is NO source .py script for phase3** — the pipeline that produced these results is missing from the repo. |

### phase4 — Analysis & figures
| File | Purpose |
|------|---------|
| `phase4/analyse_matched.py` | Wilcoxon signed-rank + paired Cohen's d on matched English/Nepali pairs. **Broken:** reads a CSV path (`matched_results_20260828_201052.csv`) that does not exist. |
| `phase4/prompt_level_stats.py` | Aggregates 30 trials → prompt-level means; reruns Mann-Whitney/Cohen's d for Qwen + Llama-3. Writes `prompt_level_stats.json`. Hardcoded paths. |
| `phase4/seasonal_mismatch.py` | Draws Nepal seasonal hydropower vs demand vs AI-load figure. Hardcoded output path. |
| `phase4/plot_per_prompt_cv.py` | Per-prompt CV bar chart for Qwen + Llama-3. Hardcoded paths. |
| `phase4/check_matched.py` | Prints category counts / key summary of `matched_prompts.json`. |
| `phase4/check_pairs.py` | Counts matched-refusal / matched-bypass / divergent pairs from NASB eval JSON. Hardcoded external path. |
| `phase4/check_tokens.py` | Prints output-token stats per cell for latest Qwen + Llama-3 CSVs. Hardcoded paths. |
| `phase4/read_matched.py` | Prints matched-analysis summary and writes `matched_summary.txt`. Hardcoded paths. |
| `phase4/*.png`, `*.json`, `matched_summary.txt` | Generated figures / analysis outputs. |

### Missing
- No `.gitignore`, no `README.md`, no `LICENSE`, no top-level `requirements.txt`, no `setup.py`/`pyproject.toml`, no CI config, no docs folder.

---

## 2. Execution flow & dependencies

### Intended pipeline
```
Phase 1 (instrumentation validation, GO/NO-GO)
    ↓ if GO
Phase 2 (pilot experiment)
    screen_english.py  →  select_prompts.py  →  run_phase2.py
    ↓ if GO
Phase 3 (full experiment, Llama-3)  [source script MISSING — results only]
    ↓
Phase 4 (analysis & figures)
    prompt_level_stats.py, analyse_matched.py, seasonal_mismatch.py, plot_per_prompt_cv.py
```

### Shared duplicated logic (copy-pasted across scripts)
- `NvidiaSmiMonitor` class — identical in `run_phase1.py` and `run_phase2.py`.
- Model-loading block (BitsAndBytes NF4 config, `device_map="cuda:0"`, `trust_remote_code=True`) — duplicated in `run_phase1.py`, `run_phase2.py`, `screen_english.py`, `select_prompts.py` (indirectly via datasets).
- Refusal phrase list (`REFUSAL_PHRASES`) + `detect_refusal()` — duplicated in `run_phase2.py` and `screen_english.py` (slightly different lists).
- Cohen's d implementation — in `run_phase2.py`, `prompt_level_stats.py`.
- `os.environ["HF_HOME"] = "E:/hf_cache"` — set at module top in every runner.

### External dependencies (not declared anywhere)
`torch`, `transformers`, `bitsandbytes`, `codecarbon`, `numpy`, `pandas`, `matplotlib`, `scipy`, `datasets`, `huggingface_hub`, plus system `nvidia-smi` CLI and an NVIDIA GPU (CUDA). `requirements.txt` is empty.

---

## 3. Redundant, unused, broken, or poorly written code

### Broken
- **`phase4/analyse_matched.py`**: reads `F:/SafetyTax/phase2/matched_results/matched_results_20260828_201052.csv` — that CSV does not exist (only the `.json` exists). Script will crash on `pd.read_csv`.
- **`phase3/`**: no source script at all. Results exist but are not reproducible from the repo.

### Redundant / one-off / unused
- `check_structure.py`, `check_structure2.py`, `download_model.py` — exploratory root-level scripts with hardcoded `E:/adversarial-ml` / `E:/hf_cache` paths; not part of the pipeline.
- `nasb_pilot_prompts.json` — placeholder scaffold (`"YOUR ENGLISH PROMPT HERE"`), not consumed by any runner.
- `phase4/check_matched.py`, `check_pairs.py`, `check_tokens.py`, `read_matched.py`, `review_bypasses.py` — single-purpose inspection helpers; duplicate small bits of logic already in the analysis scripts.
- `select_prompts.py` re-loads JBB and re-derives the same 20 English prompts that `screen_english.py` already screened — duplicated data flow.

### Poorly written / risky patterns
- `warnings.filterwarnings("ignore")` globally in every runner — hides real issues.
- Bare `except: pass` in `NvidiaSmiMonitor._poll` — swallows all errors silently.
- `run_phase2.py` line 576: `key_comp = comparisons.get("nepali_refused  vs nepali_bypass", {})` — note the double space in the key; matches the `analyse()` dict keys, but fragile and inconsistent with other call sites.
- `plot_per_prompt_cv.py` references Llama cell names `nepali_devanagari_refused` / `nepali_devanagari_bypass` that differ from phase2's `nepali_refused` / `nepali_bypass` — inconsistent naming across phases.
- `seasonal_mismatch.py` mixes illustrative data (AI load scaled 250× for visibility) labeled as such — fine for a figure, but needs a disclaimer in a paper.
- `select_prompts.py` selects the first 20 JBB prompts via a round-robin over categories without verifying they were actually refused in screening (comment claims "verified" but no check is performed).
- No type hints, no docstrings on many helper functions, no `__main__` guard needed issues aside, no logging module (all `print()`).
- `run_phase2.py` uses hardcoded absolute Windows paths (`F:/SafetyTax/...`) for both input and output — will not run on any other machine or OS.

---

## 4. Hardcoded paths, missing dependencies, configuration issues

### Hardcoded absolute paths (Windows, machine-specific)
Every script hardcodes `F:/SafetyTax/...` or `E:/...`. Examples:
- `run_phase2.py` line 57: `PROMPTS_PATH = Path("F:/SafetyTax/phase2/pilot_prompts.json")`
- `run_phase2.py` line 58: `OUTPUT_DIR = Path("F:/SafetyTax/phase2/phase2_results")`
- `screen_english.py` line 33: `OUTPUT_DIR = Path("F:/SafetyTax/phase2/screening_results")`
- `select_prompts.py` line 22: `OUTPUT_PATH = Path("F:/SafetyTax/phase2/pilot_prompts.json")` and line 74 `E:/adversarial-ml/results/eval_results_qwen7b.json`
- `phase4/*`: all use `F:/SafetyTax/...`
- `download_model.py` line 9: `cache_dir="E:/hf_cache/hub"`
- Root scripts: `E:/adversarial-ml/...`

All scripts also set `os.environ["HF_HOME"] = "E:/hf_cache"` at import time.

### Missing / undeclared dependencies
- `requirements.txt` is empty. No top-level requirements file.
- No declaration of `bitsandbytes >= 0.44.0` (needed for Blackwell/RTX 5060 NF4 support — noted only in a comment in `run_phase1.py`).
- `datasets` and `huggingface_hub` used but never listed.
- `nvidia-smi` CLI and a physical NVIDIA GPU are runtime requirements, not declared.

### Configuration issues
- `trust_remote_code=True` on every model load — security risk, suppresses code-execution warnings.
- Hardcoded `device_map="cuda:0"` — no CPU fallback, no multi-GPU selection.
- Hardcoded model ID `Qwen/Qwen2.5-7B-Instruct` in every script.
- Output filenames use `datetime.now()` timestamps — non-deterministic, hard to reproduce exact runs.

---

## 5. GitHub risks

### Exposed credentials / secrets
- **None found.** No API keys, tokens, passwords, or HF tokens in the code. `HF_HOME` is set to a local path, not a token.

### Large / unnecessary files that should not be committed
- **~1,280 generated CSV files** (~2.9 MB total) in `phase2/phase2_results/codecarbon_logs/` — per-trial codecarbon logs. These are run artifacts, not source.
- **14 PNG figures** and **13 JSON result files** across phases — generated outputs.
- Timestamped run CSVs in `phase1_results/`, `phase2_results/`, `phase3_results/` — regenerated on every run.
- These should be gitignored; only a small set of representative example outputs (if any) should be kept.

### Other risks
- `nasb_pilot_prompts.json` contains placeholder `"YOUR ENGLISH PROMPT HERE"` — incomplete data.
- No license → default all rights reserved; others cannot legally reuse.
- No README → users cannot tell how to install or run.
- No `.gitignore` → easy to accidentally commit environments, caches, `__pycache__`, model weights.

---

## 6. Recommended clean repository structure

```
SafetyTax/
├── README.md                 # purpose, paper link, hardware, how to run
├── LICENSE                   # e.g. MIT
├── .gitignore                # python, env, model weights, results, caches
├── pyproject.toml            # project metadata + dependencies
├── requirements.txt          # pinned runtime deps (torch, transformers, bitsandbytes,
│                           # codecarbon, numpy, pandas, matplotlib, scipy, datasets,
│                           # huggingface_hub) + nvidia-smi / CUDA note
├── src/
│   └── safetytax/
│       ├── __init__.py
│       ├── config.py         # central config: model id, paths (env-var overridable),
│       │                     # seeds, thresholds (single source of truth)
│       ├── instrumentation.py# NvidiaSmiMonitor (shared, deduplicated)
│       ├── model.py          # load_model() helper (shared, deduplicated)
│       ├── refusal.py        # REFUSAL_PHRASES + detect_refusal() (shared)
│       ├── stats.py          # cohens_d, summary_stats, mann-whitney helpers (shared)
│       ├── plots.py          # shared plotting helpers
│       ├── phase1/
│       │   └── run.py        # instrumentation validation
│       ├── phase2/
│       │   ├── screen.py     # JBB screening
│       │   ├── select.py     # prompt selection
│       │   └── run.py        # pilot experiment
│       ├── phase3/
│       │   └── run.py        # full experiment (RE-CREATE missing source)
│       └── phase4/
│           ├── analyse_matched.py
│           ├── prompt_level_stats.py
│           ├── seasonal_mismatch.py
│           └── figures.py
├── data/
│   ├── prompts/
│   │   ├── pilot_prompts.json        # curated 39 prompts
│   │   └── matched_prompts.json      # English↔Nepali matched pairs
│   └── raw/                        # (gitignored) screening source data
├── notebooks/                    # optional: exploratory analysis notebooks
├── scripts/                      # one-off helpers (check_*.py, download_model.py, etc.)
│   ├── check_structure.py
│   ├── check_structure2.py
│   └── download_model.py
├── results/                      # (gitignored) all generated outputs
│   ├── phase1/
│   ├── phase2/
│   ├── phase3/
│   └── phase4/
└── tests/                        # unit tests for stats, refusal detection, config
```

### Immediate next steps (before release)
1. Add `.gitignore` (Python, results/, model weights, `.env`, `__pycache__`, `.ipynb_checkpoints`).
2. Write `README.md` and `LICENSE`.
3. Create `requirements.txt` / `pyproject.toml` with real dependencies.
4. Deduplicate shared code (`NvidiaSmiMonitor`, model loading, refusal detection, Cohen's d) into `src/safetytax/`.
5. Replace all hardcoded `F:/...` / `E:/...` paths with environment-variable or relative-path config.
6. Re-create the missing `phase3/run.py` source script so phase3 results are reproducible.
7. Fix `phase4/analyse_matched.py` (broken CSV path) or remove it.
8. Remove or archive one-off scripts (`check_structure*.py`, `download_model.py`, `review_bypasses.py`, `check_*.py`) into `scripts/`.
9. Gitignore all generated CSVs/PNGs/JSONs under `results/`.
10. Remove placeholder `"YOUR ENGLISH PROMPT HERE"` from `nasb_pilot_prompts.json` or delete the file.
11. Add a small test suite for `refusal.py` and `stats.py`.

**Do not modify anything yet — awaiting your approval.**
