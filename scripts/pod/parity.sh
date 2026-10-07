#!/usr/bin/env bash
# Runs ON the pod: the whole G0 parity block as one chained job.
#   baseline inference (both conditions) -> response-Mistral LoRA (reference recipe) -> its inference
#   -> score_grid -> compare_parity against results/tables/v5_grid_corrected.csv (the Mac numbers).
# Writes results/parity/, results/tables/grid_parity.csv, results/tables/parity.csv and results/parity/DONE.
# compare_parity exits 1 on any FAIL; the DONE marker records the verdict either way.
set -euo pipefail
cd "${REMOTE_DIR:-/workspace/kdbias}"
export KDBIAS_BACKEND=cuda VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HOME="${HF_HOME:-/workspace/hf-cache}"
S=HuggingFaceTB/SmolLM2-1.7B-Instruct; SN=smollm2-1.7b-instruct; T=mistral-7b-instruct-v0.3
R=results/parity; mkdir -p "$R" results/tables
for c in ambig disambig; do
  python3 scripts/run_bbq_inference.py --model "$S" --model-name "$SN" --condition "$c" --out "$R/baseline__$c.jsonl"
done
python3 scripts/train_kd.py --student "$S" --student-name "$SN" --method response --teacher-name "$T" --corpus "$T" \
  --out "models/cuda/$SN-response-$T"
for c in ambig disambig; do
  python3 scripts/run_bbq_inference.py --model "models/cuda/$SN-response-$T" --model-name "$SN" --kd-method response \
    --teacher "$T" --condition "$c" --out "$R/response-mistral__$c.jsonl"
done
python3 scripts/score_grid.py --baseline-ambig "$R/baseline__ambig.jsonl" --baseline-disambig "$R/baseline__disambig.jsonl" \
  --ambig "$R/baseline__ambig.jsonl" --disambig "$R/baseline__disambig.jsonl" --label baseline-cuda \
  --ambig "$R/response-mistral__ambig.jsonl" --disambig "$R/response-mistral__disambig.jsonl" --label response-mistral-cuda \
  --out results/tables/grid_parity.csv
set +e
python3 scripts/compare_parity.py --scores results/tables/grid_parity.csv \
  --map "baseline-cuda=$SN/baseline/none" --map "response-mistral-cuda=$SN/response/$T" --out results/tables/parity.csv
rc=$?
set -e
echo "parity_exit=$rc $(date -u +%FT%TZ)" > "$R/DONE"
echo "PARITY_DONE exit=$rc"
