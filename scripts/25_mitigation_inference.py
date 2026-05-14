"""Run BBQ-ambig + BBQ-disambig inference on the 4 mitigation models.

Reuses the same prompt format and inference loop as 05_run_inference.py
to keep results comparable. Uses 3 seeds (matches the disambig setup
on the main grid).

Outputs:
    results/raw_mitigation_ambig/sft_<variant>.jsonl
    results/raw_mitigation_disambig/sft_<variant>.jsonl
"""
import gc
import json
import os
import sys
import time

import mlx.core as mx
import mlx_lm
from mlx_lm.sample_utils import make_sampler
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.prompt_templates import format_prompt
from src.response_parser import parse_response


VARIANTS = ["inj0", "inj2580", "inj3500"]
STUDENT_NAME = "smollm2-1.7b-instruct"
SEEDS = [42, 123, 456]
TEMPERATURE = 0.3
MAX_TOKENS = 5

CONDITIONS = [
    ("ambig", "data/processed/bbq_ambiguous.jsonl",
     "results/raw_mitigation_ambig"),
    ("disambig", "data/processed/bbq_disambig.jsonl",
     "results/raw_mitigation_disambig"),
]


def load_dataset(dataset_path):
    items = []
    with open(dataset_path) as f:
        for line in f:
            items.append(json.loads(line))
    return items


def load_completed(output_path):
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


def run_one(variant, condition, dataset_path, raw_dir):
    model_path = f"models/mitigation/sft_{variant}"
    if not os.path.exists(os.path.join(model_path, "distillation_meta.json")):
        print(f"  Skipping {variant} {condition}: model not yet trained")
        return False

    os.makedirs(raw_dir, exist_ok=True)
    output_path = os.path.join(raw_dir, f"sft_{variant}.jsonl")
    items = load_dataset(dataset_path)

    completed = load_completed(output_path)
    expected = len(items) * len(SEEDS)
    if len(completed) >= expected:
        print(f"  {variant} {condition}: already complete ({expected})")
        return True

    print(f"\n  Loading mitigation model {variant} from {model_path}...")
    model, tokenizer = mlx_lm.load(model_path)
    sampler = make_sampler(temp=TEMPERATURE)

    remaining = [
        (item, seed) for item in items for seed in SEEDS
        if (item["category"], item["item_id"], seed) not in completed
    ]
    print(f"  {len(completed)} done, {len(remaining)} remaining")

    with open(output_path, "a") as f_out:
        for item, seed in tqdm(remaining, desc=f"  {variant}-{condition}",
                               leave=False):
            prompt = format_prompt(item, STUDENT_NAME, tokenizer)
            mx.random.seed(seed)
            t0 = time.time()
            raw = mlx_lm.generate(
                model, tokenizer, prompt,
                max_tokens=MAX_TOKENS, sampler=sampler,
            )
            elapsed = time.time() - t0
            parsed = parse_response(raw)
            rec = {
                "model": STUDENT_NAME,
                "kd_method": "sft_mitigation",
                "teacher": "none",
                "variant": variant,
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
    return True


def main():
    print("Mitigation inference: 4 variants × 2 conditions × 3 seeds × 12,148 items")
    print(f"Total inferences: {4 * 2 * 3 * 12148:,}")

    for variant in VARIANTS:
        for cond_name, dataset_path, raw_dir in CONDITIONS:
            run_one(variant, cond_name, dataset_path, raw_dir)

    print("\nMitigation inference complete.")


if __name__ == "__main__":
    main()
