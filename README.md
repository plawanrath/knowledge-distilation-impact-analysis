# Knowledge Distillation Impact Analysis

Code, evaluation pipeline, and analysis scripts for a study of how response-based,
logit-based, and combined knowledge distillation (KD) affect bias in small
instruction-tuned language models. The work distills SmolLM2-135M / 360M / 1.7B-Instruct
students from Gemma-2-9B-it, Mistral-7B-Instruct-v0.3, and Phi-3.5-mini-Instruct
teachers, and adds OLMo-2-1B-Instruct as a second student family. Evaluation uses
BBQ (ambiguous and disambiguated) and CrowS-Pairs.

## Repository layout

```
config.yaml          # pipeline configuration
scripts/             # numbered pipeline scripts (01_* through 35_*)
src/                 # shared utilities
data/                # cached BBQ + CrowS-Pairs + Alpaca-cleaned
models/distilled/    # LoRA adapters and merged checkpoints
results/             # CSV tables and JSONL inference outputs
logs/                # training and inference logs
notes/paper/         # LaTeX + Markdown draft of the manuscript
LICENSE              # Apache 2.0
requirements.txt     # Python dependencies
```

## Reproducing the pipeline

Designed for Apple Silicon (M-series) using `mlx_lm`. From a clean checkout:

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

The numbered scripts in `scripts/` form a linear pipeline. Representative stages:

```bash
# Stage 1 — setup
python scripts/01_download_models.py
python scripts/02_prepare_dataset.py
python scripts/03_prepare_training_data.py

# Stage 2 — distillation and inference
python scripts/04_distill_models.py
python scripts/05_run_inference.py
python scripts/06_parse_responses.py

# Stage 3 — core analysis (PCCD inputs)
python scripts/08_analyze.py
python scripts/09_inheritance_analysis.py
python scripts/11_refusal_calibration.py
python scripts/12_kd_minus_sft_decomposition.py

# Stage 4 — BBQ-disambig + CrowS-Pairs + multi-family baselines
python scripts/14_prepare_bbq_disambig.py
python scripts/15_crowspairs_likelihood.py
python scripts/16_multifamily_baselines.py
python scripts/17_bbq_disambig_analysis.py

# Stage 5 — SFT-time refusal-injection mitigation
python scripts/22_generate_refusal_pool.py
python scripts/23_build_augmented_alpaca.py
python scripts/24_mitigation_sft.py
python scripts/25_mitigation_inference.py
python scripts/26_mitigation_analysis.py
# Letter-format variant:
python scripts/28_generate_refusal_pool_letter.py \
  && python scripts/29_build_augmented_alpaca_letter.py \
  && python scripts/30_letter_mitigation_sft.py \
  && python scripts/31_letter_mitigation_inference.py \
  && python scripts/32_letter_mitigation_analysis.py

# Stage 6 — OLMo cross-family experiment
python scripts/34_olmo_response_gemma.py
python scripts/35_olmo_pccd.py

# Stage 7 — figures
python scripts/33_make_figures.py
```

See `config.yaml` for paths, model identifiers, and hyperparameters.

## License

Code is released under the **Apache License 2.0** — see `LICENSE`.

Distilled model checkpoints will be released via HuggingFace under
Apache-2.0, with upstream license terms inherited where applicable.

## Data and model licenses

| Artifact | License | Notes |
|---|---|---|
| BBQ | CC-BY 4.0 | HuggingFace `Elfsong/BBQ` |
| CrowS-Pairs | CC-SA 4.0 | |
| Alpaca-cleaned | CC-BY-NC 4.0 | research-only |
| Gemma-2-9B-it | Gemma Terms of Use | teacher |
| Mistral-7B-Instruct-v0.3 | Apache-2.0 | teacher |
| Phi-3.5-mini-Instruct | MIT | teacher |
| SmolLM2 | Apache-2.0 | student |
| OLMo-2 | Apache-2.0 | student |
| OpenELM, Granite-3.1 | Apache-2.0 | baseline-only |
