"""Run SFT for the mitigation experiment.

Trains SmolLM2-1.7B-baseline (the most affected by silence-loss) via
LoRA on each of 4 augmented Alpaca variants. Reuses the existing
SFT path from src/distillation/response_kd.py which is already
exercised by 04_distill_models.py.

Output models:
    models/mitigation/sft_inj0/
    models/mitigation/sft_inj520/
    models/mitigation/sft_inj2580/
    models/mitigation/sft_inj3500/

Each ~3 hours on Mac (LoRA rank 16, 3 epochs, batch_size 16).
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
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.distillation.response_kd import load_teacher_responses, train_response_kd


VARIANTS = [
    ("inj0", "data/training/alpaca_sft_inj0.jsonl"),
    ("inj2580", "data/training/alpaca_sft_inj2580.jsonl"),
    ("inj3500", "data/training/alpaca_sft_inj3500.jsonl"),
]
# inj520 (1%) dropped to fit time budget — dose-response with 3 points
# (0%, 5%, 6.3%) suffices to detect monotonicity. inj520 (<1% rate)
# also has the smallest predicted effect size in our hypothesis, so
# it's the lowest-information variant to drop.
STUDENT_NAME = "smollm2-1.7b-instruct"
STUDENT_PATH = "models/students/smollm2-1.7b-instruct-bf16"
OUT_DIR_BASE = "models/mitigation"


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

    os.makedirs(OUT_DIR_BASE, exist_ok=True)

    for variant, data_path in VARIANTS:
        output_dir = os.path.join(OUT_DIR_BASE, f"sft_{variant}")
        meta_path = os.path.join(output_dir, "distillation_meta.json")
        if os.path.exists(meta_path):
            print(f"\nSkipping {variant}: already complete")
            continue

        print(f"\n{'='*60}")
        print(f"SFT MITIGATION: {variant}")
        print(f"  data:   {data_path}")
        print(f"  output: {output_dir}")
        print(f"{'='*60}")

        wait_for_memory(min_free_gb=20.0, tag=variant)

        # Load training data
        training_data = load_teacher_responses(data_path)
        print(f"  training examples: {len(training_data):,}")

        # Load student
        print(f"  loading student from {STUDENT_PATH}...")
        student_model, tokenizer = mlx_lm.load(STUDENT_PATH)

        t0 = time.time()
        student_model = train_response_kd(
            student_model, tokenizer, training_data,
            STUDENT_NAME, kd_cfg, output_dir,
        )
        elapsed = time.time() - t0
        print(f"  training completed in {elapsed:.1f}s ({elapsed/60:.1f} min)")

        meta = {
            "student": STUDENT_NAME,
            "teacher": "none",
            "method": "sft_mitigation",
            "variant": variant,
            "data_path": data_path,
            "training_time_s": round(elapsed, 2),
            "training_examples": len(training_data),
        }
        save_model(student_model, output_dir, STUDENT_PATH, meta)
        print(f"  saved to {output_dir}")

        del student_model, tokenizer
        gc.collect()
        mx.metal.clear_cache()

    print("\nAll mitigation SFT runs complete.")


if __name__ == "__main__":
    main()
