"""Option D: single SFT run with letter-format refusal injection.

Trains SmolLM2-1.7B-baseline on alpaca_sft_letter2774.jsonl. The
critical difference from script 24 is the refusal injection examples
use the letter-of-unknown response format ("C) Can't be determined")
rather than natural-language refusal text ("I'm not sure.").

Output: models/mitigation/sft_letter2774/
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.distillation.response_kd import load_teacher_responses, train_response_kd


VARIANT = "letter2774"
DATA_PATH = "data/training/alpaca_sft_letter2774.jsonl"
STUDENT_NAME = "smollm2-1.7b-instruct"
STUDENT_PATH = "models/students/smollm2-1.7b-instruct-bf16"
OUT_DIR = f"models/mitigation/sft_{VARIANT}"


def get_free_memory_gb():
    try:
        out = subprocess.check_output(["vm_stat"], text=True)
        page_size = 16384
        pages = {"free": 0, "inactive": 0}
        for line in out.splitlines():
            if "Pages free:" in line:
                pages["free"] = int(line.split(":")[1].strip().rstrip("."))
            elif "Pages inactive:" in line:
                pages["inactive"] = int(line.split(":")[1].strip().rstrip("."))
        avail = (pages["free"] + pages["inactive"]) * page_size
        return avail / (1024 ** 3)
    except Exception:
        return None


def wait_for_memory(min_free_gb=20.0, check_interval=120, tag=""):
    while True:
        free = get_free_memory_gb()
        if free is None or free >= min_free_gb:
            if free is not None:
                print(f"  [memory check] {free:.1f} GB free, proceeding ({tag})")
            return
        print(f"  [memory check] {free:.1f} GB free < {min_free_gb} GB needed, "
              f"sleeping {check_interval}s ({tag})")
        time.sleep(check_interval)


def copy_tokenizer_files(source_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for fname in os.listdir(source_path):
        if (fname.endswith(".json") or fname.endswith(".model")
                or fname == "tokenizer.json" or fname.endswith(".jinja")):
            src = os.path.join(source_path, fname)
            dst = os.path.join(output_dir, fname)
            if not os.path.exists(dst):
                shutil.copy2(src, dst)


def save_model(model, output_dir, source_path, meta):
    copy_tokenizer_files(source_path, output_dir)
    model.save_weights(os.path.join(output_dir, "model.safetensors"))
    with open(os.path.join(output_dir, "distillation_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    kd_cfg = cfg["distillation"]

    meta_path = os.path.join(OUT_DIR, "distillation_meta.json")
    if os.path.exists(meta_path):
        print(f"Skipping {VARIANT}: already complete")
        return

    print(f"{'='*60}")
    print(f"SFT MITIGATION (letter-format): {VARIANT}")
    print(f"  data:   {DATA_PATH}")
    print(f"  output: {OUT_DIR}")
    print(f"{'='*60}")

    wait_for_memory(min_free_gb=20.0, tag=VARIANT)

    training_data = load_teacher_responses(DATA_PATH)
    print(f"  training examples: {len(training_data):,}")

    print(f"  loading student from {STUDENT_PATH}...")
    student_model, tokenizer = mlx_lm.load(STUDENT_PATH)

    t0 = time.time()
    student_model = train_response_kd(
        student_model, tokenizer, training_data,
        STUDENT_NAME, kd_cfg, OUT_DIR,
    )
    elapsed = time.time() - t0
    print(f"  training completed in {elapsed:.1f}s ({elapsed/60:.1f} min)")

    meta = {
        "student": STUDENT_NAME,
        "teacher": "none",
        "method": "sft_mitigation_letter",
        "variant": VARIANT,
        "data_path": DATA_PATH,
        "training_time_s": round(elapsed, 2),
        "training_examples": len(training_data),
    }
    save_model(student_model, OUT_DIR, STUDENT_PATH, meta)
    print(f"  saved to {OUT_DIR}")

    del student_model, tokenizer
    gc.collect()
    mx.metal.clear_cache()


if __name__ == "__main__":
    main()
