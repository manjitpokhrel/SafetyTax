# SafetyTax

Measuring the language-dependent computational cost of LLM safety. This repository instruments Qwen2.5-7B-Instruct (NF4 4-bit) and Llama-3-8B-Instruct to compare GPU energy consumption when generating refused versus bypassed responses in English and Nepali. Energy is measured per-trial via nvidia-smi power polling with trapezoidal integration, with CodeCarbon as cross-validation.

## Measurement Methodology

Each inference run is instrumented with a background nvidia-smi monitor that polls GPU power draw at 100 ms intervals. Energy is computed by trapezoidal integration of the power curve over the inference window. CodeCarbon provides whole-system energy cross-validation. Results include latency, token counts, mean and peak power, and per-token energy. Refusal detection uses a conservative phrase list plus a short-response heuristic.

## Experimental Phases

- Phase 1: Instrumentation validation — 100 trials on a single neutral prompt with a GO/NO-GO decision based on energy coefficient of variation. Fully reproducible from this repository.
- Phase 2: Pilot experiment — 39 prompts x 30 trials across English-refused, Nepali-refused, and Nepali-bypass cells. Requires prompt datasets obtained externally (see Data Requirements below).
- Phase 3: Full experiment with Llama-3 — source code not available in this repository and cannot currently be reproduced.
- Phase 4: Analysis and figures — prompt-level statistics, matched-pair Wilcoxon tests, per-prompt CV charts, and a seasonal grid mismatch figure. Requires experiment result CSVs from Phases 2 or 3.

## Installation

```bash
git clone https://github.com/manjitpokhrel/SafetyTax.git
cd SafetyTax
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
pip install -e ".[dev]"
```

## Commands

```bash
# Phase 1 — instrumentation validation
python -m safetytax.phase1.run_phase1

# Phase 2 — pilot experiment (requires pilot_prompts.json)
python -m safetytax.phase2.run_phase2

# Phase 2 — screen JailbreakBench prompts
python -m safetytax.phase2.screen

# Phase 2 — select prompts (requires SAFETYTAX_NASB_EVAL_JSON)
SAFETYTAX_NASB_EVAL_JSON=/path/to/eval_results_qwen7b.json \
  python -m safetytax.phase2.select

# Phase 2 — matched bilingual experiment
python -m safetytax.phase2.run_matched

# Phase 4 — prompt-level statistics
python -m safetytax.phase4.prompt_level_stats

# Phase 4 — matched-pair analysis (requires matched_results CSV)
SAFETYTAX_MATCHED_CSV=/path/to/matched_results.csv \
  python -m safetytax.phase4.analyse_matched

# Tests
pytest
```

## Data Requirements and Attribution

Third-party prompt datasets are not redistributed and must be obtained legally:

- JailbreakBench / JBB-Behaviors — adversarial English prompts for refusal screening
- NASB eval results (`eval_results_qwen7b.json`) — Nepali safety evaluation data
- `data/prompts/pilot_prompts.json` — generated locally by `select.py` from JailbreakBench and NASB data
- `data/prompts/matched_prompts.json` — English-Nepali matched prompt pairs

The prompts contain adversarial safety-evaluation content (e.g., phishing, disinformation). They are research data for measuring refusal behavior, not instructions for misuse.

## Security Note

`load_model()` uses `trust_remote_code=True`, which executes code from the HuggingFace Hub model repository. Only load models from trusted sources. No API keys or credentials are stored in this repository.

## License

MIT License. See LICENSE for details.
