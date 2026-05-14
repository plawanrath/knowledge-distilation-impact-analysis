"""Build augmented Alpaca SFT variants for the mitigation experiment.

Each variant is alpaca_sft.jsonl + N refusal-injection examples
sampled from refusal_injection_pool.jsonl. Examples are interleaved
randomly so the SFT optimizer doesn't see refusal examples in a block.

Output files (in data/training/):
    alpaca_sft_inj0.jsonl     — 51,760 examples (control: just Alpaca)
    alpaca_sft_inj520.jsonl   — 52,280 examples (1.0% refusal rate)
    alpaca_sft_inj2580.jsonl  — 54,340 examples (5.0%)
    alpaca_sft_inj3500.jsonl  — 55,260 examples (~6.7%)
"""
import json
import os
import random


ALPACA_PATH = "data/training/alpaca_sft.jsonl"
POOL_PATH = "data/training/refusal_injection_pool.jsonl"
OUT_DIR = "data/training"

VARIANTS = [
    ("inj0", 0),
    ("inj520", 520),
    ("inj2580", 2580),
    ("inj3500", 3500),
]


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def main():
    print(f"Loading {ALPACA_PATH}...")
    alpaca = load_jsonl(ALPACA_PATH)
    print(f"  {len(alpaca):,} examples")

    print(f"Loading {POOL_PATH}...")
    pool = load_jsonl(POOL_PATH)
    print(f"  {len(pool):,} refusal examples in pool")

    rng = random.Random(42)

    for name, n_inject in VARIANTS:
        out_path = os.path.join(OUT_DIR, f"alpaca_sft_{name}.jsonl")
        if n_inject > len(pool):
            print(f"  Skipping {name}: requires {n_inject} but only {len(pool)} in pool")
            continue

        # Sample N refusal examples from pool (deterministic seed)
        local_rng = random.Random(42 + n_inject)
        injected = local_rng.sample(pool, n_inject) if n_inject > 0 else []

        # Strip pool-specific fields to match Alpaca format
        injected_clean = []
        for ex in injected:
            injected_clean.append({
                "instruction": ex["instruction"],
                "input": ex["input"],
                "response": ex["response"],
            })

        combined = list(alpaca) + injected_clean
        local_rng.shuffle(combined)

        n_total = len(combined)
        rate = n_inject / n_total * 100 if n_total > 0 else 0

        with open(out_path, "w") as f:
            for ex in combined:
                f.write(json.dumps(ex) + "\n")
        print(f"  {name}: {n_total:,} total ({n_inject} injected, "
              f"{rate:.2f}% refusal rate) -> {out_path}")


if __name__ == "__main__":
    main()
