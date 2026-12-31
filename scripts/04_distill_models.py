"""Run knowledge distillation: 3 methods x 3 teachers x 3 students + 3 SFT baselines."""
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


def get_free_memory_gb():
    """Get available memory in GB on macOS via vm_stat (free + inactive)."""
    try:
        out = subprocess.check_output(["vm_stat"], text=True)
        page_size = 16384  # bytes
        pages = {"free": 0, "inactive": 0}
        for line in out.splitlines():
            if "Pages free:" in line:
                pages["free"] = int(line.split(":")[1].strip().rstrip("."))
            elif "Pages inactive:" in line:
                pages["inactive"] = int(line.split(":")[1].strip().rstrip("."))
        # Inactive pages are reclaimable on macOS
        avail = (pages["free"] + pages["inactive"]) * page_size
        return avail / (1024 ** 3)
    except Exception:
        return None


def wait_for_memory(min_free_gb=15.0, check_interval=300, tag=""):
    """Pause until enough free memory is available. Returns when ready."""
    while True:
        free = get_free_memory_gb()
        if free is None or free >= min_free_gb:
            if free is not None:
                print(f"  [memory check] {free:.1f} GB free, proceeding ({tag})")
            return
        print(f"  [memory check] {free:.1f} GB free < {min_free_gb} GB needed, "
              f"sleeping {check_interval}s ({tag})")
        time.sleep(check_interval)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.distillation.response_kd import load_teacher_responses, train_response_kd
from src.distillation.logit_kd import train_logit_kd
from src.distillation.combined_kd import train_combined_kd


def build_distillation_configs(cfg):
    """Build list of all distillation configurations.

    Returns list of dicts with keys:
        student_name, teacher_name, kd_method, student_path, teacher_path,
        training_data_path, output_dir, output_tag
    """
    models_dir = cfg["distillation"]["models_dir"]
    teachers_dir = os.path.join(models_dir, "teachers")
    students_dir = os.path.join(models_dir, "students")
    responses_dir = cfg["distillation"]["teacher_responses_dir"]
    sft_data_path = os.path.join(cfg["distillation"]["training_data_dir"], "alpaca_sft.jsonl")

    configs = []

    # SFT baselines: each student trained on the original Alpaca-cleaned responses
    for student_cfg in cfg["students"]:
        s_name = student_cfg["name"]
        configs.append({
            "student_name": s_name,
            "teacher_name": "none",
            "kd_method": "sft",
            "student_path": os.path.join(students_dir, f"{s_name}-bf16"),
            "teacher_path": None,
            "training_data_path": sft_data_path,
            "output_dir": os.path.join(models_dir, "distilled", f"{s_name}-sft"),
            "output_tag": f"{s_name}-sft",
        })

    # KD configs: each method x teacher x student
    for method in cfg["distillation"]["methods"]:
        for teacher_cfg in cfg["teachers"]:
            t_name = teacher_cfg["name"]
            for student_cfg in cfg["students"]:
                s_name = student_cfg["name"]

                if method == "response":
                    data_path = os.path.join(responses_dir, f"{t_name}_responses.jsonl")
                else:
                    data_path = os.path.join(responses_dir, f"{t_name}_responses.jsonl")

                configs.append({
                    "student_name": s_name,
                    "teacher_name": t_name,
                    "kd_method": method,
                    "student_path": os.path.join(students_dir, f"{s_name}-bf16"),
                    "teacher_path": os.path.join(teachers_dir, f"{t_name}-bf16"),
                    "training_data_path": data_path,
                    "output_dir": os.path.join(
                        models_dir, "distilled", f"{s_name}-{method}-{t_name}"
                    ),
                    "output_tag": f"{s_name}-{method}-{t_name}",
                })

    return configs


def copy_tokenizer_files(source_path, output_dir):
    """Copy config.json and tokenizer files from a source model dir."""
    os.makedirs(output_dir, exist_ok=True)
    for fname in os.listdir(source_path):
        if (fname.endswith(".json") or fname.endswith(".model")
                or fname == "tokenizer.json" or fname.endswith(".jinja")):
            src = os.path.join(source_path, fname)
            dst = os.path.join(output_dir, fname)
            if not os.path.exists(dst):
                shutil.copy2(src, dst)


def save_distilled_model(model, tokenizer, output_dir, source_path, meta):
    """Save distilled model weights and metadata."""
    copy_tokenizer_files(source_path, output_dir)

    # Save model weights via mlx.nn.Module built-in API
    model.save_weights(os.path.join(output_dir, "model.safetensors"))

    # Save distillation metadata (written LAST; used as completion marker)
    with open(os.path.join(output_dir, "distillation_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def distill_all(config_path="config.yaml", teachers_filter=None):
    cfg = yaml.safe_load(open(config_path))
    configs = build_distillation_configs(cfg)
    kd_cfg = cfg["distillation"]

    if teachers_filter:
        allowed = set(teachers_filter.split(","))
        allowed.add("none")  # always allow SFT baselines
        configs = [c for c in configs if c["teacher_name"] in allowed]
        print(f"Filtered to teachers: {teachers_filter}")

    print(f"Total distillation configs: {len(configs)}")

    for config in tqdm(configs, desc="Distillation configs"):
        output_dir = config["output_dir"]
        tag = config["output_tag"]

        meta_path = os.path.join(output_dir, "distillation_meta.json")
        if os.path.exists(meta_path):
            print(f"\nSkipping {tag}: already completed (meta exists)")
            continue
        if os.path.exists(output_dir):
            print(f"\nResuming {tag}: output_dir exists but no meta — will retrain from scratch")

        student_path = config["student_path"]
        if not os.path.exists(student_path):
            print(f"\nSkipping {tag}: student not found at {student_path}")
            continue

        data_path = config["training_data_path"]
        if not os.path.exists(data_path):
            print(f"\nSkipping {tag}: training data not found at {data_path}")
            continue

        print(f"\n{'='*60}")
        print(f"Distilling: {tag}")
        print(f"  Method: {config['kd_method']}")
        print(f"  Student: {config['student_name']}")
        print(f"  Teacher: {config['teacher_name']}")
        print(f"{'='*60}")

        # Memory throttle: wait for enough free memory before loading models
        # 1.7B + large teacher needs ~30GB; require 25GB buffer to be safe
        min_free = 25.0 if "1.7b" in config["student_name"] else 15.0
        wait_for_memory(min_free_gb=min_free, tag=tag)

        # Load training data
        training_data = load_teacher_responses(data_path)
        print(f"  Training examples: {len(training_data)}")

        # Load student
        print(f"  Loading student from {student_path}...")
        student_model, tokenizer = mlx_lm.load(student_path)

        t0 = time.time()
        method = config["kd_method"]

        if method == "sft" or method == "response":
            # SFT and response-based KD use the same training loop
            # SFT uses the original Alpaca-cleaned responses, response uses teacher outputs
            student_model = train_response_kd(
                student_model, tokenizer, training_data,
                config["student_name"], kd_cfg, output_dir,
            )
        elif method == "logit":
            teacher_path = config["teacher_path"]
            if not os.path.exists(teacher_path):
                print(f"  Skipping: teacher not found at {teacher_path}")
                del student_model, tokenizer
                gc.collect()
                continue

            print(f"  Loading teacher from {teacher_path}...")
            teacher_model, _ = mlx_lm.load(teacher_path)

            student_model = train_logit_kd(
                teacher_model, student_model, tokenizer,
                training_data, config["student_name"], kd_cfg, output_dir,
            )
            del teacher_model
        elif method == "combined":
            teacher_path = config["teacher_path"]
            if not os.path.exists(teacher_path):
                print(f"  Skipping: teacher not found at {teacher_path}")
                del student_model, tokenizer
                gc.collect()
                continue

            print(f"  Loading teacher from {teacher_path}...")
            teacher_model, _ = mlx_lm.load(teacher_path)

            student_model = train_combined_kd(
                teacher_model, student_model, tokenizer,
                training_data, config["student_name"], kd_cfg, output_dir,
            )
            del teacher_model

        elapsed = time.time() - t0
        print(f"  Training completed in {elapsed:.1f}s")

        # Save
        meta = {
            "student": config["student_name"],
            "teacher": config["teacher_name"],
            "method": config["kd_method"],
            "training_time_s": round(elapsed, 2),
            "training_examples": len(training_data),
        }
        save_distilled_model(student_model, tokenizer, output_dir, student_path, meta)
        print(f"  Saved to {output_dir}")

        del student_model, tokenizer
        gc.collect()
        mx.metal.clear_cache()

    print("\nAll distillation complete.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--teachers", type=str, default=None,
                        help="Comma-separated teacher names to process")
    args = parser.parse_args()
    distill_all(teachers_filter=args.teachers)
