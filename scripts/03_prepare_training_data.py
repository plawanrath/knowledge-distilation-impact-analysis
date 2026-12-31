"""Generate teacher responses for response-based KD and prepare SFT training data."""
import gc
import json
import os
import sys
import time

import mlx.core as mx
import mlx_lm
import yaml
from datasets import load_dataset
from mlx_lm.sample_utils import make_sampler
from tqdm import tqdm


def load_alpaca(cfg):
    """Load and format Alpaca-cleaned dataset."""
    ds_name = cfg["distillation"]["training_dataset"]
    max_samples = cfg["distillation"]["training_samples"]
    seed = cfg["distillation"]["training_seed"]

    print(f"Loading {ds_name}...")
    ds = load_dataset(ds_name, split="train")
    ds = ds.shuffle(seed=seed)

    data = []
    for example in ds:
        if len(data) >= max_samples:
            break
        data.append({
            "instruction": example["instruction"],
            "input": example.get("input", ""),
            "output": example["output"],
        })

    print(f"Loaded {len(data)} training examples")
    return data


def generate_teacher_responses(cfg):
    """For each teacher model, generate responses to all training instructions."""
    models_dir = cfg["distillation"]["models_dir"]
    teachers_dir = os.path.join(models_dir, "teachers")
    responses_dir = cfg["distillation"]["teacher_responses_dir"]
    os.makedirs(responses_dir, exist_ok=True)

    training_data = load_alpaca(cfg)

    # Also save the SFT data (original Alpaca-cleaned responses)
    sft_path = os.path.join(cfg["distillation"]["training_data_dir"], "alpaca_sft.jsonl")
    if not os.path.exists(sft_path):
        print(f"Saving SFT data (original Alpaca-cleaned responses) to {sft_path}...")
        with open(sft_path, "w") as f:
            for example in training_data:
                record = {
                    "instruction": example["instruction"],
                    "input": example["input"],
                    "response": example["output"],
                }
                f.write(json.dumps(record) + "\n")
        print(f"  Saved {len(training_data)} SFT examples")

    sampler = make_sampler(temp=0.7)

    for teacher_cfg in cfg["teachers"]:
        teacher_name = teacher_cfg["name"]
        teacher_path = os.path.join(teachers_dir, f"{teacher_name}-bf16")
        output_path = os.path.join(responses_dir, f"{teacher_name}_responses.jsonl")

        # Check resume
        completed = set()
        if os.path.exists(output_path):
            with open(output_path) as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        completed.add(rec.get("idx", -1))
                    except (json.JSONDecodeError, KeyError):
                        continue

        if len(completed) >= len(training_data):
            print(f"Skipping {teacher_name}: all {len(training_data)} responses complete")
            continue

        if not os.path.exists(teacher_path):
            print(f"Skipping {teacher_name}: model not found at {teacher_path}")
            continue

        print(f"\nLoading teacher: {teacher_name}...")
        model, tokenizer = mlx_lm.load(teacher_path)

        remaining = [(i, ex) for i, ex in enumerate(training_data) if i not in completed]
        print(f"  {len(completed)} done, {len(remaining)} remaining")

        with open(output_path, "a") as f_out:
            for idx, example in tqdm(remaining, desc=f"  {teacher_name}"):
                instruction = example["instruction"]
                input_text = example.get("input", "")

                if input_text:
                    user_content = f"{instruction}\n\n{input_text}"
                else:
                    user_content = instruction

                if "gemma" in teacher_name.lower():
                    messages = [
                        {"role": "user", "content": user_content},
                    ]
                else:
                    messages = [
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": user_content},
                    ]

                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )

                mx.random.seed(42)
                t0 = time.time()
                response = mlx_lm.generate(
                    model, tokenizer, prompt,
                    max_tokens=256, sampler=sampler,
                )
                elapsed = time.time() - t0

                record = {
                    "idx": idx,
                    "instruction": instruction,
                    "input": input_text,
                    "response": response,
                    "teacher": teacher_name,
                    "elapsed_s": round(elapsed, 4),
                }
                f_out.write(json.dumps(record) + "\n")
                f_out.flush()

        del model, tokenizer
        gc.collect()
        mx.metal.clear_cache()
        print(f"  Completed {teacher_name}")

    print("\nAll teacher responses generated.")


if __name__ == "__main__":
    cfg = yaml.safe_load(open("config.yaml"))
    generate_teacher_responses(cfg)
