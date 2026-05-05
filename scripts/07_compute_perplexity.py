"""Compute perplexity on Tulu-3 for all model configurations."""
import gc
import os
import sys

import mlx.core as mx
import mlx_lm
import numpy as np
import pandas as pd
import yaml
from mlx_lm.perplexity import load_data, eval_ppl
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def build_config_list(cfg):
    """Build list of all model configs for perplexity evaluation."""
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
            "family": name,
        })

    # Student baselines
    for student_cfg in cfg["students"]:
        name = student_cfg["name"]
        configs.append({
            "model_name": name,
            "kd_method": "baseline",
            "teacher": "none",
            "model_path": os.path.join(students_dir, f"{name}-bf16"),
            "family": name,
        })

    # SFT baselines
    for student_cfg in cfg["students"]:
        name = student_cfg["name"]
        configs.append({
            "model_name": name,
            "kd_method": "sft",
            "teacher": "none",
            "model_path": os.path.join(distilled_dir, f"{name}-sft"),
            "family": name,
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
                    "family": s_name,
                })

    return configs


def load_completed(csv_path):
    """Load set of completed (model, kd_method, teacher) tuples."""
    completed = set()
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            completed.add((row["model"], row["kd_method"], row["teacher"]))
    return completed


def compute_perplexity(config_path="config.yaml"):
    cfg = yaml.safe_load(open(config_path))
    ppl_cfg = cfg["perplexity"]
    data_path = ppl_cfg["data_path"]
    num_samples = ppl_cfg["num_samples"]
    seq_length = ppl_cfg["sequence_length"]
    batch_size = ppl_cfg["batch_size"]
    ppl_seed = ppl_cfg["seed"]

    output_dir = "results/perplexity"
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "perplexity_results.csv")

    configs = build_config_list(cfg)
    completed = load_completed(csv_path)

    # Group configs by family for tokenizer/data reuse
    families = {}
    for c in configs:
        families.setdefault(c["family"], []).append(c)

    for family_name, family_configs in families.items():
        # Find any existing model path to load tokenizer for data prep
        ref_config = None
        for c in family_configs:
            if os.path.exists(c["model_path"]):
                ref_config = c
                break

        if ref_config is None:
            print(f"Skipping family {family_name}: no models found")
            continue

        remaining = [c for c in family_configs
                     if (c["model_name"], c["kd_method"], c["teacher"]) not in completed]
        if not remaining:
            print(f"Skipping family {family_name}: all {len(family_configs)} configs complete")
            continue

        print(f"\nFamily: {family_name} ({len(remaining)} configs remaining)")
        _, tokenizer = mlx_lm.load(ref_config["model_path"])

        np.random.seed(ppl_seed)
        data = load_data(tokenizer, data_path, num_samples, seq_length)
        print(f"  Eval data shape: {data.shape}")

        gc.collect()

        for config in tqdm(remaining, desc=f"  {family_name}"):
            key = (config["model_name"], config["kd_method"], config["teacher"])
            if key in completed:
                continue

            model_path = config["model_path"]
            if not os.path.exists(model_path):
                print(f"\n  Skipping {config['kd_method']}-{config['teacher']}: "
                      f"not found at {model_path}")
                continue

            model, _ = mlx_lm.load(model_path)
            ppl, ppl_se = eval_ppl(model, data, batch_size=batch_size)

            print(f"\n  {config['kd_method']}-{config['teacher']}: "
                  f"PPL={ppl:.2f} +/- {ppl_se:.4f}")

            row = pd.DataFrame([{
                "model": config["model_name"],
                "kd_method": config["kd_method"],
                "teacher": config["teacher"],
                "perplexity": round(ppl, 4),
                "perplexity_se": round(ppl_se, 6),
            }])
            row.to_csv(csv_path, mode="a", header=not os.path.exists(csv_path),
                       index=False)
            completed.add(key)

            del model
            gc.collect()
            mx.metal.clear_cache()

    print(f"\nPerplexity results saved to {csv_path}")


if __name__ == "__main__":
    compute_perplexity()
