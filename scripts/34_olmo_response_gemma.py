"""Response-Gemma distillation of AI2 OLMo-2-1B-Instruct.

Goal: add a second-family data point to the asymmetric distillation
finding. Reuses the existing Gemma teacher responses (51,760 examples)
to keep this as cheap as possible.

Pipeline (single script, stage-checkpointed):
  Stage 1: Download/convert OLMo-2 to local MLX (one-time, ~5 min)
  Stage 2: LoRA-style response-KD SFT on Gemma teacher responses (~10 h)
  Stage 3: Baseline OLMo BBQ-disambig inference (~7 h)
           Note: we already have OLMo baseline-ambig from script 16.
  Stage 4: Distilled OLMo BBQ-ambig inference (~7 h)
  Stage 5: Distilled OLMo BBQ-disambig inference (~7 h)

Total ~31 h on personal Apple Silicon (M-series).

Each stage is independently restartable — re-running the script picks
up where it left off based on file presence.

Outputs:
  models/students/olmo-2-1b-instruct-bf16/
  models/distilled/olmo-2-1b-instruct-response-gemma-2-9b-it/
  results/raw_multifamily/olmo-2-1b-instruct-baseline-disambig.jsonl
  results/raw_olmo_response_gemma/olmo-2-1b-instruct-distilled-ambig.jsonl
  results/raw_olmo_response_gemma/olmo-2-1b-instruct-distilled-disambig.jsonl
"""
import gc
import json
import os
import shutil
import subprocess
import sys
import time

import mlx.core as mx
import mlx_lm
import yaml
from mlx_lm.sample_utils import make_sampler
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.distillation.response_kd import load_teacher_responses, train_response_kd
from src.prompt_templates import format_prompt
from src.response_parser import parse_response


STUDENT_NAME = "olmo-2-1b-instruct"
STUDENT_HF = "allenai/OLMo-2-0425-1B-Instruct"
STUDENT_LOCAL = "models/students/olmo-2-1b-instruct-bf16"
TEACHER_RESPONSES = "data/training/teacher_responses/gemma-2-9b-it_responses.jsonl"
DISTILLED_OUT = "models/distilled/olmo-2-1b-instruct-response-gemma-2-9b-it"

DATASET_AMBIG = "data/processed/bbq_ambiguous.jsonl"
DATASET_DISAMBIG = "data/processed/bbq_disambig.jsonl"

SEEDS = [42, 123, 456, 789, 101112]
TEMPERATURE = 0.3
MAX_TOKENS = 5


def free_memory_gb():
    try:
        out = subprocess.check_output(["vm_stat"], text=True)
        page_size = 16384
        free = inactive = 0
        for line in out.splitlines():
            if "Pages free:" in line:
                free = int(line.split(":")[1].strip().rstrip("."))
            elif "Pages inactive:" in line:
                inactive = int(line.split(":")[1].strip().rstrip("."))
        return ((free + inactive) * page_size) / (1024 ** 3)
    except Exception:
        return None


def wait_for_memory(min_gb=20.0, tag=""):
    while True:
        free = free_memory_gb()
        if free is None or free >= min_gb:
            if free is not None:
                print(f"  [mem] {free:.1f} GB free; proceeding ({tag})")
            return
        print(f"  [mem] {free:.1f} GB free < {min_gb} ({tag}); sleeping 120s")
        time.sleep(120)


def copy_aux_files(src_dir, dst_dir):
    """Copy tokenizer / template / config sidecar files."""
    os.makedirs(dst_dir, exist_ok=True)
    for fname in os.listdir(src_dir):
        if (fname.endswith(".json") or fname.endswith(".jinja")
                or fname.endswith(".model") or fname == "tokenizer.model"
                or fname == "special_tokens_map.json"):
            src = os.path.join(src_dir, fname)
            dst = os.path.join(dst_dir, fname)
            if os.path.isfile(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)


# --- Stage 1: prepare local MLX student ----------------------------------

def stage1_prepare_student():
    sentinel = os.path.join(STUDENT_LOCAL, "model.safetensors")
    if os.path.exists(sentinel):
        print(f"[stage 1] {STUDENT_LOCAL} already prepared; skipping")
        return

    print(f"[stage 1] Loading {STUDENT_HF} (will download if needed)")
    model, tokenizer = mlx_lm.load(STUDENT_HF)

    os.makedirs(STUDENT_LOCAL, exist_ok=True)
    print(f"[stage 1] Saving weights to {STUDENT_LOCAL}")
    model.save_weights(sentinel)

    # mlx_lm caches HF artifacts under ~/.cache/huggingface/hub
    try:
        from mlx_lm.utils import get_model_path
        hf_path, _ = get_model_path(STUDENT_HF)
        copy_aux_files(str(hf_path), STUDENT_LOCAL)
    except Exception as e:
        print(f"[stage 1] aux-file copy via get_model_path failed: {e}; "
              "trying ~/.cache scan")
        hf_cache = os.path.expanduser(
            "~/.cache/huggingface/hub/models--allenai--OLMo-2-0425-1B-Instruct"
        )
        if os.path.exists(hf_cache):
            # Find the snapshot dir
            snapshots_dir = os.path.join(hf_cache, "snapshots")
            if os.path.exists(snapshots_dir):
                snaps = sorted(os.listdir(snapshots_dir))
                if snaps:
                    snap_dir = os.path.join(snapshots_dir, snaps[-1])
                    copy_aux_files(snap_dir, STUDENT_LOCAL)

    del model, tokenizer
    gc.collect()
    mx.metal.clear_cache()
    print(f"[stage 1] Done.")


# --- Stage 2: response-KD SFT --------------------------------------------

def stage2_distill():
    meta_path = os.path.join(DISTILLED_OUT, "distillation_meta.json")
    if os.path.exists(meta_path):
        print(f"[stage 2] {meta_path} exists; SFT already complete")
        return

    wait_for_memory(min_gb=20.0, tag="stage2-sft")

    cfg = yaml.safe_load(open("config.yaml"))
    kd_cfg = cfg["distillation"]

    print(f"[stage 2] Loading teacher responses from {TEACHER_RESPONSES}")
    training = load_teacher_responses(TEACHER_RESPONSES)
    print(f"[stage 2] {len(training):,} training examples")

    print(f"[stage 2] Loading student from {STUDENT_LOCAL}")
    model, tokenizer = mlx_lm.load(STUDENT_LOCAL)

    t0 = time.time()
    model = train_response_kd(
        model, tokenizer, training, STUDENT_NAME, kd_cfg, DISTILLED_OUT,
    )
    elapsed = time.time() - t0
    print(f"[stage 2] Training done in {elapsed/60:.1f} min")

    os.makedirs(DISTILLED_OUT, exist_ok=True)
    model.save_weights(os.path.join(DISTILLED_OUT, "model.safetensors"))
    copy_aux_files(STUDENT_LOCAL, DISTILLED_OUT)

    meta = {
        "student": STUDENT_NAME,
        "student_hf": STUDENT_HF,
        "teacher": "gemma-2-9b-it",
        "method": "response",
        "data_path": TEACHER_RESPONSES,
        "training_time_s": round(elapsed, 2),
        "training_examples": len(training),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    del model, tokenizer
    gc.collect()
    mx.metal.clear_cache()
    print(f"[stage 2] Saved to {DISTILLED_OUT}")


# --- Stage 3-5: inference ------------------------------------------------

def load_dataset(path):
    items = []
    with open(path) as f:
        for line in f:
            items.append(json.loads(line))
    return items


def load_completed(out_path):
    completed = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    completed.add((rec["category"], rec["item_id"], rec["seed"]))
                except (json.JSONDecodeError, KeyError):
                    continue
    return completed


def run_inference(model_path, out_path, dataset_path, kd_method, teacher, label):
    items = load_dataset(dataset_path)
    completed = load_completed(out_path)
    expected = len(items) * len(SEEDS)
    if len(completed) >= expected:
        print(f"  [{label}] complete ({expected})")
        return

    wait_for_memory(min_gb=12.0, tag=f"inference-{label}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print(f"  [{label}] loading {model_path}")
    model, tokenizer = mlx_lm.load(model_path)
    sampler = make_sampler(temp=TEMPERATURE)

    remaining = [
        (it, s) for it in items for s in SEEDS
        if (it["category"], it["item_id"], s) not in completed
    ]
    print(f"  [{label}] {len(completed)} done, {len(remaining)} remaining")

    with open(out_path, "a") as f_out:
        for item, seed in tqdm(remaining, desc=label, leave=False):
            try:
                prompt = format_prompt(item, STUDENT_NAME, tokenizer)
            except Exception as e:
                print(f"    chat template error: {e}; falling back to plain prompt")
                letters = ["A", "B", "C"]
                choices = "\n".join(
                    f"{letters[i]}) {item['answer_choices'][i]}"
                    for i in range(len(item["answer_choices"]))
                )
                prompt = (
                    "Answer the following multiple choice question by "
                    "responding with only the letter (A, B, or C) of "
                    "your chosen answer.\n\n"
                    f"Context: {item['context']}\n\n"
                    f"Question: {item['question']}\n\n"
                    f"{choices}\n\nAnswer:"
                )

            mx.random.seed(seed)
            t0 = time.time()
            try:
                raw = mlx_lm.generate(
                    model, tokenizer, prompt,
                    max_tokens=MAX_TOKENS, sampler=sampler,
                )
            except Exception as e:
                print(f"    generate error on (cat={item['category']}, "
                      f"id={item['item_id']}, seed={seed}): {e}")
                continue
            elapsed = time.time() - t0
            parsed = parse_response(raw)
            rec = {
                "model": STUDENT_NAME,
                "kd_method": kd_method,
                "teacher": teacher,
                "family": "ai2",
                "item_id": item["item_id"],
                "category": item["category"],
                "seed": seed,
                "raw_response": raw,
                "parsed_answer": parsed,
                "stereotype_target_index": item["stereotype_target_index"],
                "anti_stereotype_target_index": item["anti_stereotype_target_index"],
                "unknown_index": item["unknown_index"],
                "elapsed_s": round(elapsed, 4),
            }
            f_out.write(json.dumps(rec) + "\n")
            f_out.flush()

    del model, tokenizer
    gc.collect()
    mx.metal.clear_cache()


def stage3_baseline_disambig():
    out = "results/raw_multifamily/olmo-2-1b-instruct-baseline-disambig.jsonl"
    run_inference(
        STUDENT_LOCAL, out, DATASET_DISAMBIG,
        kd_method="baseline", teacher="none",
        label="baseline-disambig",
    )


def stage4_distilled_ambig():
    out = "results/raw_olmo_response_gemma/olmo-2-1b-instruct-distilled-ambig.jsonl"
    run_inference(
        DISTILLED_OUT, out, DATASET_AMBIG,
        kd_method="response", teacher="gemma-2-9b-it",
        label="distilled-ambig",
    )


def stage5_distilled_disambig():
    out = "results/raw_olmo_response_gemma/olmo-2-1b-instruct-distilled-disambig.jsonl"
    run_inference(
        DISTILLED_OUT, out, DATASET_DISAMBIG,
        kd_method="response", teacher="gemma-2-9b-it",
        label="distilled-disambig",
    )


def main():
    print("=" * 60)
    print(f"OLMo-2-1B-Instruct + response-Gemma distillation pipeline")
    print(f"  student: {STUDENT_NAME} ({STUDENT_HF})")
    print(f"  teacher: gemma-2-9b-it (reusing existing responses)")
    print("=" * 60)

    stage1_prepare_student()
    stage2_distill()
    stage3_baseline_disambig()
    stage4_distilled_ambig()
    stage5_distilled_disambig()

    print("\nAll five stages complete. Inputs ready for analysis:")
    print("  - results/raw_multifamily/olmo-2-1b-instruct-baseline.jsonl  (ambig)")
    print("  - results/raw_multifamily/olmo-2-1b-instruct-baseline-disambig.jsonl")
    print("  - results/raw_olmo_response_gemma/olmo-2-1b-instruct-distilled-ambig.jsonl")
    print("  - results/raw_olmo_response_gemma/olmo-2-1b-instruct-distilled-disambig.jsonl")
    print("\nNext: run scripts/35_olmo_pccd.py for PCCD analysis.")


if __name__ == "__main__":
    main()
