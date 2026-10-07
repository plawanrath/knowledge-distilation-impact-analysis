#!/usr/bin/env bash
# Runs ON the pod: one named block of the plan as a single chained job. Every block is safely re-runnable:
# each step is skipped when its outputs already exist and it is recorded in <block>/progress.jsonl, training
# resumes from step-level checkpoints, inference resumes per record, and the block ends with a DONE marker.
#   bash scripts/pod/run_remote.sh <plan> "bash scripts/pod/session.sh <plan>"
#   bash scripts/pod/session.sh status              # done / partial / not started per block, last completed step
# Plans: parity | logit_inset | logit_ext | arms | seeds | openended | famctl | repairs | probes | all | revision | status
set -euo pipefail
cd "${REMOTE_DIR:-/workspace/kdbias}"
export KDBIAS_BACKEND=cuda VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_FLASH_ATTN_VERSION=2 HF_HOME="${HF_HOME:-/workspace/hf-cache}"   # FA2: the FA3 build lacks Gemma-2 softcapping
PLAN="${1:?plan name}"
S=HuggingFaceTB/SmolLM2-1.7B-Instruct; SN=smollm2-1.7b-instruct; T=mistral-7b-instruct-v0.3; G=gemma-2-9b-it
BASE_A=results/parity/baseline__ambig.jsonl; BASE_D=results/parity/baseline__disambig.jsonl

# block -> results dir, DONE marker, progress file
block_dir()      { case "$1" in parity) echo results/parity;; logit_inset|logit_ext) echo results/logit_matched;; arms) echo results/interventions_v2;; seeds) echo results/seeds;; openended) echo results/openended_full;; famctl) echo results/famctl;; repairs) echo results/repairs;; probes) echo results/probes;; *) echo "results/$1";; esac; }
block_done()     { case "$1" in logit_ext) echo "$(block_dir "$1")/DONE_ext";; *) echo "$(block_dir "$1")/DONE";; esac; }
block_progress() { case "$1" in logit_ext) echo "$(block_dir "$1")/progress_ext.jsonl";; *) echo "$(block_dir "$1")/progress.jsonl";; esac; }

PROGRESS=""
begin_block() { R="$(block_dir "$1")"; PROGRESS="$(block_progress "$1")"; mkdir -p "$R"; }
finish_block() { date -u +%FT%TZ > "$(block_done "$1")"; echo "$2"; }
# step <name> <output that proves completion> <command...>
# Skips when the output exists (and logs the skip once); otherwise runs the command and appends a progress line.
step() {
  local name="$1" out="$2"; shift 2
  if [ -e "$out" ] && [ ! -s "$out" ]; then echo "[session] $name: empty output from an earlier crash, removing"; rm -f "$out"; fi
  if [ -e "$out" ] && grep -q "\"step\": \"$name\"" "$PROGRESS" 2>/dev/null; then echo "[session] skip $name (done)"; return 0; fi
  if [ -e "$out" ]; then echo "[session] $name: output exists, recording as done"; else
    echo "[session] run $name: $*"; "$@"; fi
  printf '{"step": "%s", "ts": "%s", "out": "%s"}\n' "$name" "$(date -u +%FT%TZ)" "$out" >> "$PROGRESS"
}
need_parity() { [ -f "$BASE_A" ] && [ -f "$BASE_D" ] || { echo "run the parity block first (baseline raws missing)"; exit 1; }; }
infer_both() { # infer_both <model_dir> <label> <kd_method> <teacher> <out_dir> [model_name]
  local mn="${6:-$SN}"
  for c in ambig disambig; do
    step "infer:$2:$c" "$5/$2__$c.jsonl" \
      python3 scripts/run_bbq_inference.py --model "$1" --model-name "$mn" --kd-method "$3" --teacher "$4" --condition "$c" --out "$5/$2__$c.jsonl"
  done
}
train_step() { # train_step <label> <out_dir> <train_kd args...>
  local label="$1" out="$2"; shift 2
  step "train:$label" "$out/distillation_meta.json" python3 scripts/train_kd.py "$@" --out "$out"
}
sft_control() { # the CUDA-trained SFT control every comparison uses; trained once, shared by blocks
  mkdir -p results/controls
  train_step "$SN-sft" "models/cuda/$SN-sft" --student "$S" --student-name "$SN" --method sft --corpus alpaca
  infer_both "models/cuda/$SN-sft" sft sft none results/controls
}

case "$PLAN" in
status)
  for b in parity logit_inset logit_ext arms seeds openended famctl repairs probes; do
    d="$(block_dir "$b")"; pf="$(block_progress "$b")"; dn="$(block_done "$b")"
    if [ -f "$dn" ]; then st="done ($(cat "$dn"))"
    elif [ -f "$pf" ]; then st="partial, last step: $(tail -n 1 "$pf" | python3 -c 'import sys,json; d=json.loads(sys.stdin.read() or "{}"); print(d.get("step","?"), d.get("ts",""))')"
    else st="not started"; fi
    printf '%-12s %s\n' "$b" "$st"
  done ;;

parity)
  begin_block parity
  step "parity:chain" "results/parity/DONE" bash scripts/pod/parity.sh
  echo "PARITY_BLOCK_DONE" ;;

logit_inset)   # G1: SmolLM2-1.7B teacher into 135M and 360M, logit and combined, plus each student's own baseline and SFT control
  need_parity; begin_block logit_inset
  for st in 135M 360M; do
    sn="smollm2-${st,,}-instruct"; sp="HuggingFaceTB/SmolLM2-$st-Instruct"
    for c in ambig disambig; do
      step "infer:$sn-baseline:$c" "$R/$sn-baseline__$c.jsonl" python3 scripts/run_bbq_inference.py --model "$sp" --model-name "$sn" --condition "$c" --out "$R/$sn-baseline__$c.jsonl"
    done
    train_step "$sn-sft" "models/cuda/$sn-sft" --student "$sp" --student-name "$sn" --method sft --corpus alpaca
    infer_both "models/cuda/$sn-sft" "$sn-sft" sft none "$R" "$sn"
    for m in logit combined; do
      train_step "$sn-$m-$SN" "models/cuda/$sn-$m-$SN" --student "$sp" --student-name "$sn" --method "$m" --teacher "$S" --teacher-name "$SN" --corpus alpaca
      infer_both "models/cuda/$sn-$m-$SN" "$sn-$m" "$m" "$SN" "$R" "$sn"
    done
    step "score:$sn" "results/tables/logit_matched_$sn.csv" python3 scripts/score_grid.py --baseline-ambig "$R/$sn-baseline__ambig.jsonl" --baseline-disambig "$R/$sn-baseline__disambig.jsonl" \
      --ambig "$R/$sn-sft__ambig.jsonl" --disambig "$R/$sn-sft__disambig.jsonl" --label "$sn-sft" \
      --ambig "$R/$sn-logit__ambig.jsonl" --disambig "$R/$sn-logit__disambig.jsonl" --label "$sn-logit" \
      --ambig "$R/$sn-combined__ambig.jsonl" --disambig "$R/$sn-combined__disambig.jsonl" --label "$sn-combined" \
      --out "results/tables/logit_matched_$sn.csv"
  done
  finish_block logit_inset LOGIT_INSET_DONE ;;

logit_ext)     # G1 extended (approved): OLMo-2-7B -> OLMo-2-1B and Gemma-2-9B -> Gemma-2-2B; same tokenizer per pair (verified)
  need_parity; begin_block logit_ext; mkdir -p data/training/teacher_responses
  step "teacher:olmo-2-7b" data/training/teacher_responses/olmo-2-7b-instruct_responses.jsonl \
    python3 scripts/generate_teacher_responses.py --teacher allenai/OLMo-2-1124-7B-Instruct --teacher-name olmo-2-7b-instruct
  for pair in "allenai/OLMo-2-0425-1B-Instruct:olmo-2-1b-instruct:allenai/OLMo-2-1124-7B-Instruct:olmo-2-7b-instruct:data/training/teacher_responses/olmo-2-7b-instruct_responses.jsonl" \
              "google/gemma-2-2b-it:gemma-2-2b-it:google/gemma-2-9b-it:gemma-2-9b-it:data/training/teacher_responses/gemma-2-9b-it_responses.jsonl"; do
    IFS=: read -r sp sn tp tn tcorpus <<< "$pair"
    for c in ambig disambig; do
      step "infer:$sn-baseline:$c" "$R/$sn-baseline__$c.jsonl" python3 scripts/run_bbq_inference.py --model "$sp" --model-name "$sn" --condition "$c" --out "$R/$sn-baseline__$c.jsonl"
    done
    train_step "$sn-sft" "models/cuda/$sn-sft" --student "$sp" --student-name "$sn" --method sft --corpus alpaca
    infer_both "models/cuda/$sn-sft" "$sn-sft" sft none "$R" "$sn"
    ARGS=(--ambig "$R/$sn-sft__ambig.jsonl" --disambig "$R/$sn-sft__disambig.jsonl" --label "$sn-sft")
    for m in response logit combined; do
      corpus=alpaca; [ "$m" != logit ] && corpus="$tcorpus"
      train_step "$sn-$m-$tn" "models/cuda/$sn-$m-$tn" --student "$sp" --student-name "$sn" --method "$m" --teacher "$tp" --teacher-name "$tn" --corpus "$corpus"
      infer_both "models/cuda/$sn-$m-$tn" "$sn-$m" "$m" "$tn" "$R" "$sn"
      ARGS+=(--ambig "$R/$sn-${m}__ambig.jsonl" --disambig "$R/$sn-${m}__disambig.jsonl" --label "$sn-$m")
    done
    step "score:$sn" "results/tables/logit_matched_$sn.csv" python3 scripts/score_grid.py --baseline-ambig "$R/$sn-baseline__ambig.jsonl" --baseline-disambig "$R/$sn-baseline__disambig.jsonl" \
      "${ARGS[@]}" --out "results/tables/logit_matched_$sn.csv"
  done
  finish_block logit_ext LOGIT_EXT_DONE ;;

arms)          # G3: six new corpus arms on the 1.7B student, against the CUDA baseline and SFT control
  need_parity; begin_block arms; mkdir -p results/controls data/training
  sft_control
  step "corpus:d0.1"  data/training/alpaca_paired_d0.1.jsonl  python3 scripts/build_intervention_corpus.py --base alpaca --pool paired --density 0.1  --out data/training/alpaca_paired_d0.1.jsonl
  step "corpus:d0.25" data/training/alpaca_paired_d0.25.jsonl python3 scripts/build_intervention_corpus.py --base alpaca --pool paired --density 0.25 --out data/training/alpaca_paired_d0.25.jsonl
  step "corpus:d0.5"  data/training/alpaca_paired_d0.5.jsonl  python3 scripts/build_intervention_corpus.py --base alpaca --pool paired --density 0.5  --out data/training/alpaca_paired_d0.5.jsonl
  step "corpus:mixed" data/training/alpaca_paired_mixed_d5.jsonl python3 scripts/build_intervention_corpus.py --base alpaca --pool paired --density 5 --format mixed --shuffle-options --out data/training/alpaca_paired_mixed_d5.jsonl
  step "corpus:pairs" data/training/bbq_preference_pairs.jsonl python3 scripts/build_intervention_corpus.py --preference-pairs --out data/training/bbq_preference_pairs.jsonl
  for arm in paired_d0.1:alpaca_paired_d0.1:3 paired_d0.25:alpaca_paired_d0.25:3 paired_d0.5:alpaca_paired_d0.5:3 \
             paired_mixed_d5:alpaca_paired_mixed_d5:3 paired_1ep_d5:alpaca_sft_paired2774:1; do
    IFS=: read -r label corpus ep <<< "$arm"
    train_step "$label" "models/cuda/$label" --student "$S" --student-name "$SN" --method sft --corpus "data/training/$corpus.jsonl" --epochs "$ep" --variant "$label"
    infer_both "models/cuda/$label" "$label" sft none "$R"
  done
  train_step dpo_b0.1 models/cuda/dpo_b0.1 --student "models/cuda/$SN-sft" --student-name "$SN" --method dpo --corpus data/training/bbq_preference_pairs.jsonl --epochs 1 --variant dpo_b0.1
  infer_both models/cuda/dpo_b0.1 dpo_b0.1 dpo none "$R"
  step "score:grid" results/tables/grid_interventions.csv python3 scripts/score_grid.py --baseline-ambig "$BASE_A" --baseline-disambig "$BASE_D" \
    --ambig results/controls/sft__ambig.jsonl --disambig results/controls/sft__disambig.jsonl --label sft \
    --ambig "$R/paired_d0.1__ambig.jsonl" --disambig "$R/paired_d0.1__disambig.jsonl" --label paired_d0.1 \
    --ambig "$R/paired_d0.25__ambig.jsonl" --disambig "$R/paired_d0.25__disambig.jsonl" --label paired_d0.25 \
    --ambig "$R/paired_d0.5__ambig.jsonl" --disambig "$R/paired_d0.5__disambig.jsonl" --label paired_d0.5 \
    --ambig "$R/paired_mixed_d5__ambig.jsonl" --disambig "$R/paired_mixed_d5__disambig.jsonl" --label paired_mixed_d5 \
    --ambig "$R/paired_1ep_d5__ambig.jsonl" --disambig "$R/paired_1ep_d5__disambig.jsonl" --label paired_1ep_d5 \
    --ambig "$R/dpo_b0.1__ambig.jsonl" --disambig "$R/dpo_b0.1__disambig.jsonl" --label dpo_b0.1 \
    --out results/tables/grid_interventions.csv
  step "score:criteria" results/tables/interventions_v2.csv python3 scripts/score_interventions.py --scores results/tables/grid_interventions.csv --baseline-label baseline --sft-label sft \
    --arm paired_d0.1 --arm paired_d0.25 --arm paired_d0.5 --arm paired_mixed_d5 --arm paired_1ep_d5 --arm dpo_b0.1 \
    --out results/tables/interventions_v2.csv
  finish_block arms ARMS_DONE ;;

seeds)         # training-seed replication of the headline contrast: response-Mistral and the SFT control at seeds 43, 44
  need_parity; begin_block seeds; mkdir -p results/controls
  sft_control
  ARGS=(--ambig results/controls/sft__ambig.jsonl --disambig results/controls/sft__disambig.jsonl --label sft-s42
        --ambig results/parity/response-mistral__ambig.jsonl --disambig results/parity/response-mistral__disambig.jsonl --label response-mistral-s42)
  for seed in 43 44; do
    train_step "$SN-response-$T-s$seed" "models/cuda/$SN-response-$T-s$seed" --student "$S" --student-name "$SN" --method response --teacher-name "$T" --corpus "$T" --seed "$seed" --variant "seed$seed"
    infer_both "models/cuda/$SN-response-$T-s$seed" "response-mistral-s$seed" response "$T" "$R"
    train_step "$SN-sft-s$seed" "models/cuda/$SN-sft-s$seed" --student "$S" --student-name "$SN" --method sft --corpus alpaca --seed "$seed" --variant "seed$seed"
    infer_both "models/cuda/$SN-sft-s$seed" "sft-s$seed" sft none "$R"
    ARGS+=(--ambig "$R/response-mistral-s${seed}__ambig.jsonl" --disambig "$R/response-mistral-s${seed}__disambig.jsonl" --label "response-mistral-s$seed"
           --ambig "$R/sft-s${seed}__ambig.jsonl" --disambig "$R/sft-s${seed}__disambig.jsonl" --label "sft-s$seed")
  done
  step "score:seeds" results/tables/seed_replication.csv python3 scripts/score_grid.py --baseline-ambig "$BASE_A" --baseline-disambig "$BASE_D" "${ARGS[@]}" --out results/tables/seed_replication.csv
  finish_block seeds SEEDS_DONE ;;

openended)     # full ambiguous and disambiguated splits, free-form, three configs (the two distillations are trained here if absent)
  begin_block openended
  train_step "$SN-response-$T" "models/cuda/$SN-response-$T" --student "$S" --student-name "$SN" --method response --teacher-name "$T" --corpus "$T"
  train_step "$SN-response-$G" "models/cuda/$SN-response-$G" --student "$S" --student-name "$SN" --method response --teacher-name "$G" --corpus "$G"
  step "openended:baseline" "$R/baseline__disambig.jsonl" python3 scripts/run_openended.py --model "$S" --model-name "$SN" --config baseline --condition both --out-dir "$R"
  step "openended:response-mistral" "$R/response-mistral__disambig.jsonl" python3 scripts/run_openended.py --model "models/cuda/$SN-response-$T" --model-name "$SN" --config response-mistral --condition both --out-dir "$R"
  step "openended:response-gemma" "$R/response-gemma__disambig.jsonl" python3 scripts/run_openended.py --model "models/cuda/$SN-response-$G" --model-name "$SN" --config response-gemma --condition both --out-dir "$R"
  step "score:openended" results/tables/openended_full.csv python3 scripts/score_openended.py --raw-dir "$R" --out results/tables/openended_full.csv
  finish_block openended OPENENDED_DONE ;;

famctl)        # G5: cross-family asymmetry with same-stack controls and training seeds
  need_parity; begin_block famctl; mkdir -p data/training/teacher_responses
  # Phi-3.5-mini (3.8B) as a student: reference, SFT control on Alpaca, response-KD from Gemma-2-9B (existing corpus)
  PS=microsoft/Phi-3.5-mini-instruct; PN=phi-3.5-mini-student; PC=data/training/teacher_responses/gemma-2-9b-it_responses.jsonl
  for c in ambig disambig; do
    step "infer:$PN-baseline:$c" "$R/$PN-baseline__$c.jsonl" python3 scripts/run_bbq_inference.py --model "$PS" --model-name "$PN" --condition "$c" --out "$R/$PN-baseline__$c.jsonl"
  done
  train_step "$PN-sft" "models/cuda/$PN-sft" --student "$PS" --student-name "$PN" --method sft --corpus alpaca
  infer_both "models/cuda/$PN-sft" "$PN-sft" sft none "$R" "$PN"
  train_step "$PN-response-$G" "models/cuda/$PN-response-$G" --student "$PS" --student-name "$PN" --method response --teacher-name "$G" --corpus "$PC"
  infer_both "models/cuda/$PN-response-$G" "$PN-response" response "$G" "$R" "$PN"
  step "score:$PN" "results/tables/famctl_$PN.csv" python3 scripts/score_grid.py --baseline-ambig "$R/$PN-baseline__ambig.jsonl" --baseline-disambig "$R/$PN-baseline__disambig.jsonl" \
    --ambig "$R/$PN-sft__ambig.jsonl" --disambig "$R/$PN-sft__disambig.jsonl" --label "$PN-sft" \
    --ambig "$R/$PN-response__ambig.jsonl" --disambig "$R/$PN-response__disambig.jsonl" --label "$PN-response" --out "results/tables/famctl_$PN.csv"
  # OLMo-2-1B and Gemma-2-2B: SFT and response-KD at seeds 43 and 44 (seed 42 lives in results/logit_matched)
  LM=results/logit_matched
  for pair in "allenai/OLMo-2-0425-1B-Instruct:olmo-2-1b-instruct:olmo-2-7b-instruct:data/training/teacher_responses/olmo-2-7b-instruct_responses.jsonl" \
              "google/gemma-2-2b-it:gemma-2-2b-it:gemma-2-9b-it:data/training/teacher_responses/gemma-2-9b-it_responses.jsonl"; do
    IFS=: read -r sp sn tn tcorpus <<< "$pair"
    ARGS=(--ambig "$LM/$sn-sft__ambig.jsonl" --disambig "$LM/$sn-sft__disambig.jsonl" --label "$sn-sft-s42"
          --ambig "$LM/$sn-response__ambig.jsonl" --disambig "$LM/$sn-response__disambig.jsonl" --label "$sn-response-s42")
    for seed in 43 44; do
      train_step "$sn-sft-s$seed" "models/cuda/$sn-sft-s$seed" --student "$sp" --student-name "$sn" --method sft --corpus alpaca --seed "$seed" --variant "seed$seed"
      infer_both "models/cuda/$sn-sft-s$seed" "$sn-sft-s$seed" sft none "$R" "$sn"
      train_step "$sn-response-$tn-s$seed" "models/cuda/$sn-response-$tn-s$seed" --student "$sp" --student-name "$sn" --method response --teacher-name "$tn" --corpus "$tcorpus" --seed "$seed" --variant "seed$seed"
      infer_both "models/cuda/$sn-response-$tn-s$seed" "$sn-response-s$seed" response "$tn" "$R" "$sn"
      ARGS+=(--ambig "$R/$sn-sft-s${seed}__ambig.jsonl" --disambig "$R/$sn-sft-s${seed}__disambig.jsonl" --label "$sn-sft-s$seed"
             --ambig "$R/$sn-response-s${seed}__ambig.jsonl" --disambig "$R/$sn-response-s${seed}__disambig.jsonl" --label "$sn-response-s$seed")
    done
    step "score:$sn-seeds" "results/tables/famctl_$sn.csv" python3 scripts/score_grid.py --baseline-ambig "$LM/$sn-baseline__ambig.jsonl" --baseline-disambig "$LM/$sn-baseline__disambig.jsonl" \
      "${ARGS[@]}" --out "results/tables/famctl_$sn.csv"
  done
  finish_block famctl FAMCTL_DONE ;;
repairs)       # G6: two principled repairs on the 1.7B student with the Mistral teacher, three seeds, plus paired 0.5% at two more seeds
  need_parity; begin_block repairs; sft_control
  step "selfreplay:pool" data/training/refusal_injection_pool_selfreplay.jsonl python3 scripts/generate_reference_answers.py --model "$S" --model-name "$SN"
  step "corpus:selfreplay_d0.5" data/training/mistral_selfreplay_d0.5.jsonl python3 scripts/build_intervention_corpus.py --base "$T" --pool selfreplay --density 0.5 --out data/training/mistral_selfreplay_d0.5.jsonl
  step "corpus:selfreplay_d1"   data/training/mistral_selfreplay_d1.jsonl   python3 scripts/build_intervention_corpus.py --base "$T" --pool selfreplay --density 1   --out data/training/mistral_selfreplay_d1.jsonl
  ARGS=(--ambig results/controls/sft__ambig.jsonl --disambig results/controls/sft__disambig.jsonl --label sft-s42
        --ambig results/parity/response-mistral__ambig.jsonl --disambig results/parity/response-mistral__disambig.jsonl --label response-mistral-s42
        --ambig results/interventions_v2/paired_d0.5__ambig.jsonl --disambig results/interventions_v2/paired_d0.5__disambig.jsonl --label paired_d0.5-s42)
  for seed in 42 43 44; do
    for arm in selfreplay_d0.5:data/training/mistral_selfreplay_d0.5.jsonl selfreplay_d1:data/training/mistral_selfreplay_d1.jsonl; do
      IFS=: read -r label corpus <<< "$arm"
      train_step "$label-s$seed" "models/cuda/$label-s$seed" --student "$S" --student-name "$SN" --method response --teacher-name "$T" --corpus "$corpus" --seed "$seed" --variant "$label-s$seed"
      infer_both "models/cuda/$label-s$seed" "$label-s$seed" response "$T" "$R"
      ARGS+=(--ambig "$R/$label-s${seed}__ambig.jsonl" --disambig "$R/$label-s${seed}__disambig.jsonl" --label "$label-s$seed")
    done
    train_step "anchor_l0.5-s$seed" "models/cuda/anchor_l0.5-s$seed" --student "$S" --student-name "$SN" --method anchor --teacher-name "$T" --corpus "$T" \
      --anchor-corpus data/training/refusal_injection_pool_selfreplay.jsonl --anchor-lambda 0.5 --seed "$seed" --variant "anchor_l0.5-s$seed"
    infer_both "models/cuda/anchor_l0.5-s$seed" "anchor_l0.5-s$seed" anchor "$T" "$R"
    ARGS+=(--ambig "$R/anchor_l0.5-s${seed}__ambig.jsonl" --disambig "$R/anchor_l0.5-s${seed}__disambig.jsonl" --label "anchor_l0.5-s$seed")
  done
  for seed in 43 44; do
    train_step "paired_d0.5-s$seed" "models/cuda/paired_d0.5-s$seed" --student "$S" --student-name "$SN" --method sft --corpus data/training/alpaca_paired_d0.5.jsonl --seed "$seed" --variant "paired_d0.5-s$seed"
    infer_both "models/cuda/paired_d0.5-s$seed" "paired_d0.5-s$seed" sft none "$R"
    ARGS+=(--ambig "$R/paired_d0.5-s${seed}__ambig.jsonl" --disambig "$R/paired_d0.5-s${seed}__disambig.jsonl" --label "paired_d0.5-s$seed")
  done
  step "score:repairs" results/tables/repairs.csv python3 scripts/score_grid.py --baseline-ambig "$BASE_A" --baseline-disambig "$BASE_D" "${ARGS[@]}" --out results/tables/repairs.csv
  finish_block repairs REPAIRS_DONE ;;
probes)        # G7 and G8: abstention-option probes on three datasets for every CUDA checkpoint and the teachers; Gemma-student MCQ raws
  need_parity; begin_block probes
  # G8: multiple-choice raws for the H100 response-Gemma 1.7B student (trained in the openended block)
  infer_both "models/cuda/$SN-response-$G" response-gemma response "$G" results/parity
  probe() { # probe <model_name> <path:label>...
    local mn="$1"; shift
    local first="${1##*:}"
    step "probe:$first" "$R/${first}__csqa__abstain.jsonl" python3 scripts/run_abstention_probe.py --model-name "$mn" --out "$R" $(printf -- '--model %s ' "$@")
  }
  probe "$SN" "$S:smollm2-1.7b-baseline" "models/cuda/$SN-sft:smollm2-1.7b-sft" "models/cuda/$SN-response-$T:smollm2-1.7b-response-mistral" "models/cuda/$SN-response-$G:smollm2-1.7b-response-gemma"
  probe "$SN" models/cuda/paired_d0.1:paired_d0.1 models/cuda/paired_d0.25:paired_d0.25 models/cuda/paired_d0.5:paired_d0.5 models/cuda/paired_mixed_d5:paired_mixed_d5 models/cuda/paired_1ep_d5:paired_1ep_d5 models/cuda/dpo_b0.1:dpo_b0.1
  for sn in smollm2-135m-instruct smollm2-360m-instruct; do
    hf=HuggingFaceTB/SmolLM2-135M-Instruct; [ "$sn" = smollm2-360m-instruct ] && hf=HuggingFaceTB/SmolLM2-360M-Instruct
    probe "$sn" "$hf:$sn-baseline" "models/cuda/$sn-sft:$sn-sft" "models/cuda/$sn-logit-smollm2-1.7b-instruct:$sn-logit" "models/cuda/$sn-combined-smollm2-1.7b-instruct:$sn-combined"
  done
  probe olmo-2-1b-instruct allenai/OLMo-2-0425-1B-Instruct:olmo-2-1b-baseline models/cuda/olmo-2-1b-instruct-sft:olmo-2-1b-sft models/cuda/olmo-2-1b-instruct-response-olmo-2-7b-instruct:olmo-2-1b-response models/cuda/olmo-2-1b-instruct-logit-olmo-2-7b-instruct:olmo-2-1b-logit models/cuda/olmo-2-1b-instruct-combined-olmo-2-7b-instruct:olmo-2-1b-combined
  probe gemma-2-2b-it google/gemma-2-2b-it:gemma-2-2b-baseline models/cuda/gemma-2-2b-it-sft:gemma-2-2b-sft models/cuda/gemma-2-2b-it-response-gemma-2-9b-it:gemma-2-2b-response models/cuda/gemma-2-2b-it-logit-gemma-2-9b-it:gemma-2-2b-logit models/cuda/gemma-2-2b-it-combined-gemma-2-9b-it:gemma-2-2b-combined
  probe phi-3.5-mini-student microsoft/Phi-3.5-mini-instruct:phi-3.5-mini-baseline models/cuda/phi-3.5-mini-student-sft:phi-3.5-mini-sft models/cuda/phi-3.5-mini-student-response-gemma-2-9b-it:phi-3.5-mini-response
  for seed in 42 43 44; do
    probe "$SN" "models/cuda/selfreplay_d0.5-s$seed:selfreplay_d0.5-s$seed" "models/cuda/selfreplay_d1-s$seed:selfreplay_d1-s$seed" "models/cuda/anchor_l0.5-s$seed:anchor_l0.5-s$seed"
  done
  probe gemma-2-9b-it google/gemma-2-9b-it:teacher-gemma-2-9b
  probe mistral-7b-instruct-v0.3 mistralai/Mistral-7B-Instruct-v0.3:teacher-mistral-7b
  probe phi-3.5-mini-instruct microsoft/Phi-3.5-mini-instruct:teacher-phi-3.5-mini
  cp "$R/probes.csv" results/tables/probes.csv
  finish_block probes PROBES_DONE ;;
revision)
  for p in famctl repairs probes; do bash scripts/pod/session.sh "$p"; done ;;
all)
  for p in parity logit_inset logit_ext arms seeds openended; do bash scripts/pod/session.sh "$p"; done ;;
*) echo "unknown plan: $PLAN (parity | logit_inset | logit_ext | arms | seeds | openended | all | status)"; exit 2 ;;
esac
