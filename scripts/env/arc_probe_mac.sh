#!/usr/bin/env bash
# ARC-Easy format-capture probe on the Mac (MLX, inference only) for the existing 1.7B checkpoints:
# variant 1 = plain four-option ARC (accuracy); variant 2 = with a BBQ-style abstention option (unknown-pick rate).
set -euo pipefail
cd "$(dirname "$0")/../.."
M=(models/students/smollm2-1.7b-instruct-bf16:baseline
   models/distilled/smollm2-1.7b-instruct-sft:sft
   models/distilled/smollm2-1.7b-instruct-response-mistral-7b-instruct-v0.3:response-mistral
   models/distilled/smollm2-1.7b-instruct-response-gemma-2-9b-it:response-gemma
   models/phase2/sft_letter523:letter_1pct
   models/phase2/sft_letter1056:letter_2pct
   models/mitigation/sft_letter2774:letter_5pct
   models/phase2/sft_letter3896:letter_7pct
   models/phase2/sft_paired2774:paired_sft_5pct
   models/phase2/kd_gemma_paired2774:paired_kd_5pct)
ARGS=(); for m in "${M[@]}"; do ARGS+=(--model "$m"); done
KDBIAS_BACKEND=mlx ./venv/bin/python scripts/run_arc_probe.py "${ARGS[@]}" --backend mlx --out results/arc_probe
KDBIAS_BACKEND=mlx ./venv/bin/python scripts/run_arc_probe.py "${ARGS[@]}" --backend mlx --with-unknown --out results/arc_probe_unknown
date -u +%FT%TZ > results/arc_probe/DONE; echo ARC_PROBE_DONE
