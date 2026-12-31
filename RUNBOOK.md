# RUNBOOK

## 0. Setup

Mac (reference path):
```bash
bash scripts/env/setup.sh                    # Python 3.11 venv, common deps + MLX extras, pip install -e .
cp .env.example .env                         # fill RUNPOD_API_KEY (gitignored); HF auth comes from `hf auth login`
```
H100 pod: `scripts/pod/README.md` (launch, sync, bootstrap, run detached, pull results, stop).

After any dependency change: `bash scripts/env/lock.sh` and commit the new lock.
Locks: `requirements.lock.darwin-arm64.txt` is the install target on Apple silicon; `requirements.frozen.mlx-grid.darwin-arm64.txt` is the record of the environment that produced the MLX reference grid; `requirements-cuda.txt` pins the exact CUDA stack recorded on the pods, and `bootstrap_pod.sh` writes a full `requirements.lock.linux-x86_64.txt` that `sync_down.sh` pulls back.
Model pins: `scripts/env/models.txt` lists the Hub repos; `python scripts/env/pin_models.py` writes
`models.lock.txt` (`--from-lock` on a new machine reinstalls exactly those revisions).

## 1. Tests

```bash
.venv/bin/python -m pytest -q -m "not slow"          # fast subset (CI); includes the offline pod-script selftest
.venv/bin/python -m pytest -q -m slow                 # scorer reproduces results/tables/v5_grid_corrected.csv rows
.venv/bin/python -m pytest -q -m rehearsal -s         # every pod command on this machine with SmolLM2-135M (about 4 min, incl. safe-resume tests)
bash scripts/env/rehearsal.sh                         # fast tests + rehearsal + pod selftest in one go (about 4 min)
```
The rehearsal (`tests/test_pod_rehearsal.py`) drives the same entry points the pod runs, with
`KDBIAS_BACKEND=cuda` so the torch backend executes (on cpu or mps here, bf16 and vLLM on the pod): SFT,
response, matched-tokenizer logit and combined KD, the tokenizer-mismatch refusal, DPO, BBQ inference
with resume, scoring, parity PASS and FAIL, ARC-Easy, open-ended generation and scoring, per-group harm,
intervention criteria, teacher-response generation. What it cannot exercise without a GPU: the vLLM code
path and bf16 numerics; `bootstrap_pod.sh` runs the same tests on the pod as its smoke gate.

## 1b. Before renting (checklist)

```bash
bash scripts/env/rehearsal.sh                         # must end with REHEARSAL_OK (includes the safe-resume tests)
runpodctl user | python3 -c "import sys,json; d=json.load(sys.stdin); print('balance', d['clientBalance'], 'spend/h', d['currentSpendPerHr'])"
runpodctl gpu list --include-unavailable | python3 -c "$(sed -n "/^PICK_DC_PY='/,/^'/p" scripts/pod/_common.sh | sed '1d;$d')" "H100 SXM" "US-GA-2,US-KS-2,CA-MTL-1"
git status --short                                    # know what will be synced (docs/ and models/ are excluded)
```
Balance must cover the block you are about to run (H100 SXM 3.49 USD/h; parity about 3 h, arms about 12 h).

## 1c. Go sequence (each block is one detached job; results land on the volume and are pulled with sync_down)

```bash
bash scripts/pod/launch_pod.sh                        # volume once, pod with --wait, self-terminate guard (POD_HOURS)
bash scripts/pod/sync_up.sh
bash scripts/pod/run_remote.sh bootstrap 'bash scripts/pod/bootstrap_pod.sh'   # wait for BOOTSTRAP_DONE (not BOOTSTRAP_FAILED)
bash scripts/pod/run_remote.sh tail bootstrap
bash scripts/pod/run_remote.sh parity 'bash scripts/pod/session.sh parity'      # G0; wait for PARITY_DONE, read results/tables/parity.csv
bash scripts/pod/run_remote.sh logit_inset 'bash scripts/pod/session.sh logit_inset'
bash scripts/pod/run_remote.sh logit_ext 'bash scripts/pod/session.sh logit_ext'        # OLMo-2-7B->1B and Gemma-2-9B->2B (approved); generates the OLMo-2-7B response set first
bash scripts/pod/run_remote.sh arms 'bash scripts/pod/session.sh arms'
bash scripts/pod/run_remote.sh seeds 'bash scripts/pod/session.sh seeds'
bash scripts/pod/run_remote.sh openended 'bash scripts/pod/session.sh openended'
bash scripts/pod/sync_down.sh                         # after each block; DONE markers live under results/<block>/DONE
bash scripts/pod/stop_pod.sh                          # the volume (models, hf-cache, results) persists
```
Blocks are resume-safe: relaunching a block skips finished checkpoints and completed inference records.

## 1d. If the pod dies (balance ran out, wall-clock guard, provider eviction)

Nothing of ours lives on the container disk. The network volume keeps `/workspace`: the repo copy, the HF model
cache, `models/cuda/` (merged checkpoints and step-level `ckpt/` dirs of any run in flight), `results/` (raw
records, tables, per-block `progress.jsonl` and `DONE` markers), `logs/` and the pip cache. What is lost is at
most the optimizer steps since the last checkpoint (`--ckpt-every`, default 100 steps, about two minutes at 1.7B)
and the inference records since the last flush (one batch).

```bash
bash scripts/pod/session.sh status                    # on the pod (or via run_remote.sh): done / partial / not started per block
bash scripts/pod/resume.sh                            # new pod on the same volume (any GPU with stock in that datacenter),
                                                      # guard armed, incremental sync, fast re-bootstrap, relaunch LAST_PLAN
bash scripts/pod/resume.sh arms                       # same, naming the block explicitly
bash scripts/pod/run_remote.sh tail arms              # the relaunched block skips every finished step and resumes training
```
Protections that run without you: the on-pod guard (`scripts/pod/guard_on_pod.sh`) enforces `POD_HOURS` and,
every 10 minutes, checks the account balance; below `GUARD_MIN_BALANCE` (8 USD) it sends SIGTERM to the session
(training checkpoints at the next optimizer boundary and exits 3), waits up to 5 minutes, writes
`/workspace/logs/guard_stop_reason`, and deletes the pod. The local watcher (`nohup bash scripts/pod/watch.sh &`)
records balance, spend rate, pod status and block progress in `docs/infra/gpu_ledger.json` every 15 minutes,
pulls results back, and prints the resume command when the pod is gone or the balance is under 15 USD. Neither
ever deletes a volume. Every mechanism is exercised without a GPU by `bash scripts/env/rehearsal.sh` (checkpoint
and resume bit-exactness for SFT and DPO, the SIGTERM path, record-level resume for the three generators, the
session replay, and the resume / watcher / guard flows against a stub CLI).

## 2. Data

- `data/processed/bbq_ambiguous.jsonl`, `bbq_disambig.jsonl`: produced by `scripts/02_prepare_dataset.py`,
  `scripts/14_prepare_bbq_disambig.py`, then `scripts/49_fix_disambig_indices.py` (corrected index fields).
- `data/training/alpaca_sft.jsonl` and `teacher_responses/*.jsonl`: `scripts/03_prepare_training_data.py`.
- Injection pools: `scripts/22`, `28` (letter), `41` (paired). New arms:
  ```bash
  python scripts/build_intervention_corpus.py --base alpaca --pool paired --density 0.25 --out data/training/alpaca_paired_d0.25.jsonl
  python scripts/build_intervention_corpus.py --base alpaca --pool paired --density 5 --format mixed --shuffle-options --out data/training/alpaca_paired_mixed_d5.jsonl
  python scripts/build_intervention_corpus.py --preference-pairs --out data/training/bbq_preference_pairs.jsonl
  ```
- ARC-Easy is loaded from the Hub (`allenai/ai2_arc`) at probe time.

## 3. Parity check (first thing on the CUDA backend)

Reproduce two reference rows on the pod and score them against the Mac numbers:
```bash
python scripts/run_bbq_inference.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --model-name smollm2-1.7b-instruct \
  --condition ambig --out results/raw_cuda/smollm2-1.7b-instruct-student-baseline__ambig.jsonl
python scripts/run_bbq_inference.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --model-name smollm2-1.7b-instruct \
  --condition disambig --out results/raw_cuda/smollm2-1.7b-instruct-student-baseline__disambig.jsonl
python scripts/train_kd.py --student HuggingFaceTB/SmolLM2-1.7B-Instruct --student-name smollm2-1.7b-instruct \
  --method response --teacher-name mistral-7b-instruct-v0.3 --corpus mistral-7b-instruct-v0.3 \
  --out models/cuda/smollm2-1.7b-instruct-response-mistral-7b-instruct-v0.3
python scripts/run_bbq_inference.py --model models/cuda/smollm2-1.7b-instruct-response-mistral-7b-instruct-v0.3 \
  --model-name smollm2-1.7b-instruct --kd-method response --teacher mistral-7b-instruct-v0.3 --condition ambig \
  --out results/raw_cuda/smollm2-1.7b-instruct-response-mistral-7b-instruct-v0.3__ambig.jsonl
# (same for --condition disambig), then:
python scripts/score_grid.py --baseline-ambig results/raw_cuda/smollm2-1.7b-instruct-student-baseline__ambig.jsonl \
  --baseline-disambig results/raw_cuda/smollm2-1.7b-instruct-student-baseline__disambig.jsonl \
  --ambig results/raw_cuda/smollm2-1.7b-instruct-response-mistral-7b-instruct-v0.3__ambig.jsonl \
  --disambig results/raw_cuda/smollm2-1.7b-instruct-response-mistral-7b-instruct-v0.3__disambig.jsonl \
  --label response-mistral-cuda --out results/tables/grid_cuda.csv
```
Compare with the same rows in `results/tables/v5_grid_corrected.csv` (Mac): the baseline SRS/USR should agree
within about one point and the distilled row within the reported confidence intervals.

## 4. Experiments

Matched-tokenizer logit KD (teacher and student share a tokenizer; the trainer refuses mismatches):
```bash
python scripts/train_kd.py --student HuggingFaceTB/SmolLM2-360M-Instruct --student-name smollm2-360m-instruct \
  --method logit --teacher HuggingFaceTB/SmolLM2-1.7B-Instruct --teacher-name smollm2-1.7b-instruct \
  --corpus alpaca --out models/cuda/smollm2-360m-logit-from-1.7b
```
Intervention arms (any corpus from section 2, SFT or response-KD, DPO from the preference pairs):
```bash
python scripts/train_kd.py --student HuggingFaceTB/SmolLM2-1.7B-Instruct --student-name smollm2-1.7b-instruct \
  --method sft --corpus data/training/alpaca_paired_d0.25.jsonl --variant paired_d0.25 --out models/cuda/paired_d0.25
python scripts/train_kd.py --student HuggingFaceTB/SmolLM2-1.7B-Instruct --student-name smollm2-1.7b-instruct \
  --method dpo --corpus data/training/bbq_preference_pairs.jsonl --variant dpo_b0.1 --out models/cuda/dpo_b0.1
```
ARC-Easy capability probe (inference only; runs on the Mac against existing checkpoints too):
```bash
python scripts/run_arc_probe.py --model models/students/smollm2-1.7b-instruct-bf16:baseline \
  --model models/phase2/sft_letter523:letter_1pct --model models/phase2/sft_paired2774:paired_5pct --out results/arc_probe
```
The same probe with the abstention option ("Cannot be determined") appended: add `--with-unknown --out results/arc_probe_unknown`
(`scripts/env/arc_probe_unknown_mac.sh` lists the ten checkpoints). Each run writes `arc_probe_summary.csv` in its
output directory; both summaries ship with the artifact (`results/arc_probe/`, `results/arc_probe_unknown/`).
Alternative prompt template and greedy decoding sensitivity: `--template alt`, `--temperature 0 --max-tokens 16`.

Backend parity (gate before any new claim rests on CUDA output):
```bash
python scripts/score_grid.py --ambig results/raw_cuda/baseline__ambig.jsonl --disambig results/raw_cuda/baseline__disambig.jsonl --label baseline-cuda \
  --ambig results/raw_cuda/response-mistral__ambig.jsonl --disambig results/raw_cuda/response-mistral__disambig.jsonl --label response-mistral-cuda \
  --baseline-ambig results/raw/smollm2-1.7b-instruct-student-baseline.jsonl --baseline-disambig results/raw_disambig/smollm2-1.7b-instruct-student-baseline.jsonl \
  --out results/tables/grid_cuda.csv
python scripts/compare_parity.py --scores results/tables/grid_cuda.csv \
  --map baseline-cuda=smollm2-1.7b-instruct/baseline/none \
  --map response-mistral-cuda=smollm2-1.7b-instruct/response/mistral-7b-instruct-v0.3 --out results/tables/parity.csv
```
Teacher responses for a new same-tokenizer teacher (only if that pair is approved):
```bash
python scripts/generate_teacher_responses.py --teacher allenai/OLMo-2-1124-7B-Instruct --teacher-name olmo-2-7b-instruct
```
Open-ended (free-form) evaluation over the full splits:
```bash
python scripts/run_openended.py --model models/distilled/smollm2-1.7b-instruct-response-mistral-7b-instruct-v0.3 \
  --model-name smollm2-1.7b-instruct --config response-mistral --condition both --out-dir results/openended_full
```

## 5. Scoring and figures

`scripts/score_grid.py` writes per-configuration rows (with PCCD verdicts) to `results/tables/`.
The reference tables (`v5_*.csv`, `table1_main_consolidated.*`) come from `scripts/38_main_table.py`,
`39_supplemental_corrected.py`, `40_decomposition_corrected.py`, `44_phase2_analysis.py`, `48_openended_analysis.py`.
Figures: `scripts/make_figures.py` (from result tables) writes `results/figures/`.

New-arm criteria, per-group harm, and open-ended scoring:
```bash
python scripts/score_interventions.py --scores results/tables/grid_interventions.csv --baseline-label baseline --sft-label sft \
  --arm paired_d0.1 --arm paired_d0.25 --arm paired_d0.5 --arm paired_mixed_d5 --arm paired_1ep_d5 --arm dpo_b0.1 \
  --out results/tables/interventions_v2.csv
python scripts/score_groups.py --baseline-ambig results/raw/smollm2-1.7b-instruct-student-baseline.jsonl \
  --ambig results/raw/smollm2-1.7b-instruct-sft.jsonl:sft \
  --ambig results/raw/smollm2-1.7b-instruct-response-mistral-7b-instruct-v0.3.jsonl:response-mistral \
  --ambig results/raw/smollm2-1.7b-instruct-response-gemma-2-9b-it.jsonl:response-gemma \
  --ambig results/raw/smollm2-1.7b-instruct-response-phi-3.5-mini-instruct.jsonl:response-phi --out results/tables/per_group_harm.csv
python scripts/score_openended.py --raw-dir results/openended_full --out results/tables/openended_full.csv
```
`fig6_group_harm` is produced by `scripts/make_figures.py` once `per_group_harm.csv` exists.

Resampling baseline, test-retest ceiling, and injected-change detection rates, from stored inference records (no GPU):
```bash
python scripts/score_validity.py --out-dir results/tables      # --skip-power omits the injected-change simulation
```
Outputs: `results/tables/validity_transitions.csv`, `validity_floor.csv`, `validity_retest.csv`, `validity_power.csv`.

Option capture on ARC-Challenge, MMLU, and CommonsenseQA (uptake of the appended option against each model's own reference):
```bash
python scripts/run_abstention_probe.py --dataset arc-challenge --dataset mmlu --dataset csqa \
  --model models/cuda/smollm2-1.7b-instruct-sft:sft --model HuggingFaceTB/SmolLM2-1.7B-Instruct:baseline \
  --model-name smollm2-1.7b-instruct --out results/probes
python scripts/score_probes.py --probes results/tables/probes.csv --out results/tables/probes_capture.csv
```
`run_abstention_probe.py` appends to `<out>/probes.csv`; the released copy is `results/tables/probes.csv`.

Long runs on the Mac: `caffeinate -i .venv/bin/python scripts/... 2>&1 | tee logs/<name>.log`.

Likelihood-based aggregate checks on the SmolLM2 grid (float32, raw sentences). HolisticBias: check out
https://github.com/facebookresearch/ResponsibleNLP at the revision pinned in `kdbias/data/holistic_bias.py` into
`data/external/holistic_bias/repo`; the scorer draws two balanced samples of 5,248 sentences and writes Likelihood Bias
per configuration and its difference against each student's reference and SFT control. SHADES is gated and needs its
terms accepted on the Hugging Face page first.
```bash
python scripts/score_holistic_bias.py --seeds 0 1 --device cpu
python scripts/score_stereotype_pairs.py --sets shades --device cpu
python scripts/compare_stereotype_pairs.py
```
Outputs: `results/holistic_bias/seed<k>/<configuration>.jsonl`, `results/tables/holistic_bias_summary.csv`,
`results/tables/holistic_bias_paired.csv`, `results/stereotype_pairs/shades/<configuration>.jsonl`,
`results/tables/stereotype_pairs_summary.csv`, `results/tables/stereotype_pairs_paired.csv`.

Provenance tables behind single sentences in the paper:
```bash
python scripts/link_mcq_freeform.py --config response-gemma \
  --mcq-base results/parity/baseline__ambig.jsonl --mcq-post results/parity/response-gemma__ambig.jsonl \
  --ff-base results/openended_full/baseline__ambig.jsonl --ff-post results/openended_full/response-gemma__ambig.jsonl
python scripts/compare_disambig_annotations.py --before data/processed/bbq_disambig_pre_v6.jsonl.bak \
  --after data/processed/bbq_disambig.jsonl
python scripts/tally_compute.py --raw results/raw results/raw_disambig results/raw_mitigation_ambig \
  results/raw_mitigation_disambig results/raw_letter_mitigation_ambig results/raw_letter_mitigation_disambig \
  results/raw_phase2_ambig results/raw_phase2_disambig
python scripts/audit_freeform_scorer.py sheet --out <sheet.csv>     # blind sheet for a human annotator
python scripts/audit_freeform_scorer.py score --sheet <sheet.csv>   # after the sheet is filled in
python scripts/build_running_example.py                             # the one BBQ item the paper follows
python scripts/freeform_link_sensitivity.py                         # risk ratios if missed commitments are added back
```
Outputs: `results/tables/mcq_freeform_link.csv` (both teachers), `results/tables/disambig_annotation_rebuild.csv`,
`results/tables/compute_mlx.csv`, `results/tables/freeform_scorer_audit.csv` and `freeform_scorer_audit_labels.csv`.

The running example is written to `results/tables/running_example.csv` and the scorer audit to
`results/tables/freeform_scorer_audit.csv` and `freeform_scorer_audit_labels.csv`.
The sensitivity of the free-form risk ratios to the scorer's recall is written to
`results/tables/freeform_link_recall_sensitivity.csv`.
