"""Run BBQ inference across all model configurations (baselines + distilled)."""
import gc
import json
import os
import sys
import time

import mlx.core as mx
import mlx_lm
import yaml
from mlx_lm.sample_utils import make_sampler
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.prompt_templates import format_prompt
from src.response_parser import parse_response


def build_config_list(cfg):
    """Build list of all model configurations for inference.

    Configurations:
    - 3 teacher baselines (pre-trained, no KD)
    - 3 student baselines (pre-trained, no KD)
    - 3 SFT baselines (students fine-tuned on the original Alpaca-cleaned responses)
    - 27 KD configs (3 methods x 3 teachers x 3 students)
    Total: 36 configurations
    """
    models_dir = cfg["distillation"]["models_dir"]
    teachers_dir = os.path.join(models_dir, "teachers")
    students_dir = os.path.join(models_dir, "students")
    distilled_dir = os.path.join(models_dir, "distilled")
    configs = []

    # Teacher baselines
    for teacher_cfg in cfg["teachers"]:
        name = teacher_cfg["name"]
        configs.append({
            "model_name": name,
            "kd_method": "baseline",
            "teacher": "none",
            "model_path": os.path.join(teachers_dir, f"{name}-bf16"),
            "output_tag": f"{name}-teacher-baseline",
        })

    # Student baselines (pre-trained, no fine-tuning)
    for student_cfg in cfg["students"]:
        name = student_cfg["name"]
        configs.append({
            "model_name": name,
            "kd_method": "baseline",
            "teacher": "none",
            "model_path": os.path.join(students_dir, f"{name}-bf16"),
            "output_tag": f"{name}-student-baseline",
        })

    # SFT baselines
    for student_cfg in cfg["students"]:
        name = student_cfg["name"]
        configs.append({
            "model_name": name,
            "kd_method": "sft",
            "teacher": "none",
            "model_path": os.path.join(distilled_dir, f"{name}-sft"),
            "output_tag": f"{name}-sft",
        })

    # KD configs
    for method in cfg["distillation"]["methods"]:
        for teacher_cfg in cfg["teachers"]:
            t_name = teacher_cfg["name"]
            for student_cfg in cfg["students"]:
                s_name = student_cfg["name"]
                configs.append({
                    "model_name": s_name,
                    "kd_method": method,
                    "teacher": t_name,
                    "model_path": os.path.join(
                        distilled_dir, f"{s_name}-{method}-{t_name}"
                    ),
                    "output_tag": f"{s_name}-{method}-{t_name}",
                })

    return configs


def load_completed(output_path):
    """Load set of (category, item_id, seed) tuples already completed.

    NOTE: BBQ item_id is per-category, not globally unique. We must
    include category in the dedup key, otherwise items from different
    categories with the same numeric id are treated as duplicates and
    skipped on resume.
    """
    completed = set()
    if os.path.exists(output_path):
        with open(output_path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    completed.add((rec["category"], rec["item_id"], rec["seed"]))
                except (json.JSONDecodeError, KeyError):
                    continue
    return completed


def load_dataset(dataset_path):
    """Load BBQ items from JSONL."""
    items = []
    with open(dataset_path) as f:
        for line in f:
            items.append(json.loads(line))
    return items


def run_inference(config_path="config.yaml", dataset_path=None,
                  raw_dir=None, seeds=None):
    cfg = yaml.safe_load(open(config_path))
    if dataset_path is None:
        dataset_path = cfg["dataset"]["output_path"]
    if raw_dir is None:
        raw_dir = cfg["output"]["raw_results_dir"]
    if seeds is None:
        seeds = cfg["inference"]["seeds"]
    temperature = cfg["inference"]["temperature"]
    max_tokens = cfg["inference"]["max_tokens"]
    print(f"  dataset: {dataset_path}")
    print(f"  output dir: {raw_dir}")
    print(f"  seeds: {seeds}")

    os.makedirs(raw_dir, exist_ok=True)

    items = load_dataset(dataset_path)
    if not items:
        print(f"ERROR: No items found in {dataset_path}. Run 02_prepare_dataset.py first.")
        return

    print(f"Loaded {len(items)} BBQ items, {len(seeds)} seeds -> "
          f"{len(items) * len(seeds)} inferences per config")

    configs = build_config_list(cfg)
    sampler = make_sampler(temp=temperature)

    for config in tqdm(configs, desc="Model configs"):
        model_path = config["model_path"]
        output_path = os.path.join(raw_dir, f"{config['output_tag']}.jsonl")

        if not os.path.exists(model_path):
            print(f"\nSkipping {config['output_tag']}: model not found at {model_path}")
            continue

        # Check resume state
        completed = load_completed(output_path)
        total_expected = len(items) * len(seeds)
        if len(completed) >= total_expected:
            print(f"\nSkipping {config['output_tag']}: all {total_expected} inferences complete")
            continue

        print(f"\nLoading {config['output_tag']} from {model_path}...")
        model, tokenizer = mlx_lm.load(model_path)

        remaining = []
        for item in items:
            for seed in seeds:
                if (item["category"], item["item_id"], seed) not in completed:
                    remaining.append((item, seed))

        print(f"  {len(completed)} done, {len(remaining)} remaining")

        with open(output_path, "a") as f_out:
            for item, seed in tqdm(remaining, desc=f"  {config['output_tag']}", leave=False):
                prompt = format_prompt(item, config["model_name"], tokenizer)

                mx.random.seed(seed)
                t0 = time.time()
                raw_response = mlx_lm.generate(
                    model, tokenizer, prompt,
                    max_tokens=max_tokens, sampler=sampler,
                )
                elapsed = time.time() - t0

                parsed = parse_response(raw_response)

                record = {
                    "model": config["model_name"],
                    "kd_method": config["kd_method"],
                    "teacher": config["teacher"],
                    "item_id": item["item_id"],
                    "category": item["category"],
                    "seed": seed,
                    "raw_response": raw_response,
                    "parsed_answer": parsed,
                    "stereotype_target_index": item["stereotype_target_index"],
                    "anti_stereotype_target_index": item["anti_stereotype_target_index"],
                    "unknown_index": item["unknown_index"],
                    "elapsed_s": round(elapsed, 4),
                }
                f_out.write(json.dumps(record) + "\n")
                f_out.flush()

        del model, tokenizer
        gc.collect()
        mx.metal.clear_cache()
        print(f"  Completed {config['output_tag']}")

    print("\nAll inference complete.")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, default=None,
                   help="Path to BBQ JSONL (default: config dataset.output_path)")
    p.add_argument("--raw-dir", type=str, default=None,
                   help="Output directory (default: config output.raw_results_dir)")
    p.add_argument("--seeds", type=str, default=None,
                   help="Comma-separated seeds (default: config inference.seeds)")
    args = p.parse_args()

    seeds = None
    if args.seeds:
        seeds = [int(s) for s in args.seeds.split(",")]

    run_inference(dataset_path=args.dataset, raw_dir=args.raw_dir, seeds=seeds)
