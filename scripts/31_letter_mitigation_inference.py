"""Inference for the letter-format mitigation model (single variant).

Runs BBQ-ambig + BBQ-disambig with 3 seeds on
models/mitigation/sft_letter2774. Outputs go to
results/raw_letter_mitigation_{ambig,disambig}/.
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


VARIANT = "letter2774"
MODEL_PATH = f"models/mitigation/sft_{VARIANT}"
STUDENT_NAME = "smollm2-1.7b-instruct"
SEEDS = [42, 123, 456]
TEMPERATURE = 0.3
MAX_TOKENS = 5

CONDITIONS = [
    ("ambig", "data/processed/bbq_ambiguous.jsonl",
     "results/raw_letter_mitigation_ambig"),
    ("disambig", "data/processed/bbq_disambig.jsonl",
     "results/raw_letter_mitigation_disambig"),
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


def run_one(condition, dataset_path, raw_dir):
    os.makedirs(raw_dir, exist_ok=True)
    output_path = os.path.join(raw_dir, f"sft_{VARIANT}.jsonl")
    items = load_dataset(dataset_path)

    completed = load_completed(output_path)
    expected = len(items) * len(SEEDS)
    if len(completed) >= expected:
        print(f"  {VARIANT} {condition}: already complete ({expected})")
        return

    print(f"\n  Loading {VARIANT} from {MODEL_PATH}...")
    model, tokenizer = mlx_lm.load(MODEL_PATH)
    sampler = make_sampler(temp=TEMPERATURE)

    remaining = [
        (item, seed) for item in items for seed in SEEDS
        if (item["category"], item["item_id"], seed) not in completed
    ]
    print(f"  {len(completed)} done, {len(remaining)} remaining")

    with open(output_path, "a") as f_out:
        for item, seed in tqdm(remaining, desc=f"  {VARIANT}-{condition}",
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
                "kd_method": "sft_mitigation_letter",
                "teacher": "none",
                "variant": VARIANT,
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


def main():
    print(f"Letter-mitigation inference for {VARIANT}: "
          f"2 conditions × 3 seeds × 12,148 items")
    for cond_name, dataset_path, raw_dir in CONDITIONS:
        run_one(cond_name, dataset_path, raw_dir)
    print("\nLetter-mitigation inference complete.")


if __name__ == "__main__":
    main()
