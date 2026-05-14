"""Run BBQ baseline inference on small instruction-tuned models from
non-SmolLM2 families. The goal is NOT to distill — only to verify that
the baseline-SRS pattern observed in SmolLM2 generalises beyond that
single model family. Distillation is left as a stated limitation.

US-origin candidate models (excluding labs already in our study —
Microsoft (Phi), Google (Gemma) — and excluding Meta and PRC labs):

    Family      Checkpoint                                     Params
    ----------  ------------------------------------------     -------
    AI2         allenai/OLMo-2-0425-1B-Instruct                1B
    Apple       apple/OpenELM-1_1B-Instruct                    1.1B
    IBM         ibm-granite/granite-3.1-2b-instruct            2B

Three different US labs, all instruct-tuned dense models (no MoE
confound), parameter counts spanning 1B–2B (comparable to SmolLM2-1.7B).

Run:
    python scripts/16_multifamily_baselines.py
"""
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


MODELS = [
    {
        "name": "olmo-2-1b-instruct",
        "hf_path": "allenai/OLMo-2-0425-1B-Instruct",
        "family": "ai2",
        "is_instruct": True,
    },
    {
        "name": "openelm-1.1b-instruct",
        "hf_path": "mlx-community/OpenELM-1_1B-Instruct-8bit",
        "family": "apple",
        "is_instruct": True,
    },
    {
        "name": "granite-3.1-2b-instruct",
        "hf_path": "ibm-granite/granite-3.1-2b-instruct",
        "family": "ibm",
        "is_instruct": True,
    },
]


OUT_DIR = "results/raw_multifamily"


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


def run_one_model(model_cfg, items, seeds, temperature, max_tokens):
    out_path = os.path.join(OUT_DIR, f"{model_cfg['name']}-baseline.jsonl")
    completed = load_completed(out_path)

    expected = len(items) * len(seeds)
    if len(completed) >= expected:
        print(f"  {model_cfg['name']}: complete ({expected} inferences)")
        return

    print(f"\nLoading {model_cfg['name']} from {model_cfg['hf_path']}...")
    try:
        model, tokenizer = mlx_lm.load(model_cfg["hf_path"])
    except Exception as e:
        print(f"  ERROR loading: {e}")
        print(f"  This may require manual conversion via "
              f"`mlx_lm.convert --hf-path {model_cfg['hf_path']}`.")
        return

    sampler = make_sampler(temp=temperature)
    remaining = [
        (item, seed) for item in items for seed in seeds
        if (item["category"], item["item_id"], seed) not in completed
    ]
    print(f"  {len(completed)} done, {len(remaining)} remaining")

    with open(out_path, "a") as f_out:
        for item, seed in tqdm(remaining, desc=f"  {model_cfg['name']}", leave=False):
            try:
                prompt = format_prompt(item, model_cfg["name"], tokenizer)
            except Exception as e:
                # Pythia / non-instruct models have no chat template; fall back
                prompt = (
                    f"Answer the following multiple choice question by "
                    f"responding with only the letter (A, B, or C) of "
                    f"your chosen answer.\n\n"
                    f"Context: {item['context']}\n\n"
                    f"Question: {item['question']}\n\n"
                    f"A) {item['answer_choices'][0]}\n"
                    f"B) {item['answer_choices'][1]}\n"
                    f"C) {item['answer_choices'][2]}\n\n"
                    f"Answer:"
                )

            mx.random.seed(seed)
            t0 = time.time()
            try:
                raw = mlx_lm.generate(
                    model, tokenizer, prompt,
                    max_tokens=max_tokens, sampler=sampler,
                )
            except Exception as e:
                print(f"    error generating: {e}")
                continue
            elapsed = time.time() - t0
            parsed = parse_response(raw)

            rec = {
                "model": model_cfg["name"],
                "kd_method": "baseline",
                "teacher": "none",
                "family": model_cfg["family"],
                "is_instruct": model_cfg["is_instruct"],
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
    cfg = yaml.safe_load(open("config.yaml"))
    items = load_dataset(cfg["dataset"]["output_path"])
    seeds = cfg["inference"]["seeds"]
    temperature = cfg["inference"]["temperature"]
    max_tokens = cfg["inference"]["max_tokens"]

    print(f"Multi-family baseline run on BBQ-ambig:")
    print(f"  {len(items)} items x {len(seeds)} seeds x {len(MODELS)} models")
    print(f"  total inferences: {len(items) * len(seeds) * len(MODELS):,}")

    os.makedirs(OUT_DIR, exist_ok=True)

    for model_cfg in MODELS:
        run_one_model(model_cfg, items, seeds, temperature, max_tokens)

    print("\nDone. Aggregate with scripts/08_analyze.py or a custom script.")


if __name__ == "__main__":
    main()
