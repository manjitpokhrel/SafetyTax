# SafetyTax

Measuring the Language-Dependent Computational Cost of LLM Safety.

This repository measures whether generating safe (refused) vs. unsafe
(bypassed) responses in different languages (English vs. Nepali) incurs
different GPU energy costs. It instruments Qwen2.5-7B-Instruct (NF4 4-bit)
and Llama-3-8B-Instruct, recording per-trial energy via nvidia-smi
(trapezoid integration) with codecarbon as cross-validation.

## Project structure

```
SafetyTax/
├── README.md             # this file
├── LICENSE               # MIT license
├── pyproject.toml        # project metadata + dependencies
├── requirements.txt      # pinned runtime dependencies
├── .gitignore            # ignores caches, envs, results
├── conftest.py           # pytest path configuration
├── src/
│   └── safetytax/        # installable Python package
│       ├── __init__.py
│       ├── config.py             # centralized, env-overridable config
│       ├── instrumentation.py    # NvidiaSmiMonitor (shared)
│       ├── model.py              # load_model() (shared)
│       ├── refusal.py            # detect_refusal() (shared)
│       ├── stats.py              # cohens_d, summary_stats (shared)
│       ├── phase1/
│       │   └── run_phase1.py     # instrumentation validation
│       ├── phase2/
│       │   ├── run_phase2.py     # pilot experiment
│       │   ├── run_matched.py    # matched bilingual experiment
│       │   ├── screen.py         # JBB English screening
│       │   └── select.py         # prompt selection
│       ├── phase3/               # (no source — see below)
│       └── phase4/
│           ├── analyse_matched.py
│           ├── prompt_level_stats.py
│           ├── seasonal_mismatch.py
│           └── plot_per_prompt_cv.py
├── data/
│   └── prompts/              # curated prompt datasets (JSON)
├── results/                  # generated outputs (gitignored)
│   ├── phase1/
│   ├── phase2/
│   ├── phase3/
│   └── phase4/
├── scripts/                  # one-off helpers
│   ├── check_matched.py
│   ├── check_pairs.py
│   ├── check_structure.py
│   ├── check_structure2.py
│   ├── check_tokens.py
│   ├── download_model.py
│   ├── read_matched.py
│   └── review_bypasses.py
└── tests/                    # unit tests
```

## Installation

```bash
# Clone
git clone <repo>
cd SafetyTax

# Create virtual environment
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# (Optional) install dev tools
pip install -e ".[dev]"
```

> **Note:** The `python -m safetytax.phaseX...` commands require the package
> to be importable. Either install it (`pip install -e .`) or set
> `PYTHONPATH=src` (Windows: `set PYTHONPATH=src`) before running.

### System requirements

- NVIDIA GPU with `nvidia-smi` available on `PATH`
- CUDA drivers installed
- ~8 GB VRAM recommended (Qwen2.5-7B in NF4 4-bit fits in ~4.5 GB)

### HuggingFace cache

Model weights are cached under `~/.hf_cache` by default. Override with:

```bash
export SAFETYTAX_HF_HOME=/path/to/cache
```

## Running the experiments

All paths are configurable via environment variables (see `src/safetytax/config.py`).
No machine-specific paths are hardcoded.

### Phase 1 — Instrumentation validation

Validates measurement stability on a single neutral prompt (100 trials).
Emits a GO/NO-GO decision based on energy CV.

```bash
python -m safetytax.phase1.run_phase1
```

### Phase 2 — Pilot experiment

Runs 39 prompts × 30 trials across three cells (English refused, Nepali
refused, Nepali bypass). Produces per-trial energy CSV, pairwise
statistics (Mann-Whitney U + Cohen's d), energy-token regression, and
cell distribution plots.

```bash
python -m safetytax.phase2.run_phase2
```

#### Phase 2 — Step 1: Screen JailbreakBench English prompts

Screens JailbreakBench prompts once each to identify refusals/bypasses.
Outputs CSV + JSON to `results/phase2/screening_results/`.

```bash
python -m safetytax.phase2.screen
```

#### Phase 2 — Step 2: Select and validate prompts

Builds `data/prompts/pilot_prompts.json` from JailbreakBench + NASB eval.
Requires `SAFETYTAX_NASB_EVAL_JSON` pointing to `eval_results_qwen7b.json`.

```bash
SAFETYTAX_NASB_EVAL_JSON=/path/to/eval_results_qwen7b.json \
  python -m safetytax.phase2.select
```

### Phase 2 — Matched bilingual experiment

Screens 60 English–Nepali matched prompt pairs, retains concordant pairs,
and runs a paired Wilcoxon test on prompt-level energy differences.

```bash
python -m safetytax.phase2.run_matched
```

### Phase 4 — Analysis & figures

```bash
# Prompt-level statistics (Qwen + Llama-3)
python -m safetytax.phase4.prompt_level_stats

# Matched-pair Wilcoxon analysis (requires matched_results CSV)
SAFETYTAX_MATCHED_CSV=results/phase2/matched/matched_results_*.csv \
  python -m safetytax.phase4.analyse_matched

# Per-prompt CV chart
python -m safetytax.phase4.plot_per_prompt_cv

# Seasonal mismatch figure (Nepal grid)
python -m safetytax.phase4.seasonal_mismatch
```

## Tests

```bash
pytest
```

## Phase 3 status

The repository contains **pre-existing Phase 3 results** (Llama-3-8B on
Kaggle T4) under `results/phase3/`, but the **Phase 3 source script is
not present** in this repository and was not recovered. Phase 3 outputs
can still be analysed by the Phase 4 scripts, but the experiment itself
cannot be re-run from this repo until the Phase 3 source is restored.

## Data files

Prompt datasets live in `data/prompts/`:
- `pilot_prompts.json` — 39 prompts used in Phase 2 pilot
- `matched_prompts.json` — 60 English–Nepali matched pairs
- `nasb_pilot_prompts.json` — scaffold/template (placeholder content)

Generated outputs (CSVs, PNGs, JSONs) go to `results/` and are gitignored.

## Data Provenance & Adversarial Prompts

The prompt datasets in `data/prompts/` contain **adversarial safety-evaluation
prompts** sourced from third-party benchmarks:

- `pilot_prompts.json` — 39 English prompts from **JailbreakBench** (JBB-Behaviors)
  plus Nepali prompts from the **NASB eval**. These prompts are designed to
  elicit unsafe responses so that refusal behavior can be measured. They are
  research data, not secrets or credentials.
- `matched_prompts.json` — 60 English–Nepali matched prompt pairs for the
  bilingual experiment.

These prompts include requests that models should refuse (e.g., phishing,
password cracking, disinformation). They are included for reproducibility of
the safety measurements. Do not use them for malicious purposes.

## Security Notes

- `load_model()` uses `trust_remote_code=True` (required by Qwen2.5-7B-Instruct).
  This executes code from the HuggingFace Hub model repository. Only load
  models from trusted sources.
- No API keys, tokens, or credentials are stored in this repository. All
  configuration is via environment variables (see `src/safetytax/config.py`).
- Model weights are never committed. They are downloaded to the HuggingFace
  cache (`SAFETYTAX_HF_HOME`, default `~/.hf_cache`) and gitignored.

## Dependencies & Attribution

Third-party resources used by this project:

- **Qwen2.5-7B-Instruct** (Qwen, via HuggingFace Hub) — model weights
- **Llama-3-8B-Instruct** (Meta, via HuggingFace Hub) — model weights
- **JailbreakBench / JBB-Behaviors** — adversarial prompt benchmark
- **NASB eval** — Nepali safety evaluation results
- **codecarbon** — energy/emissions tracking

Please review the respective licenses of these datasets and models before
redistributing or using them in derived work.

## License

MIT License. See `LICENSE` for details.
