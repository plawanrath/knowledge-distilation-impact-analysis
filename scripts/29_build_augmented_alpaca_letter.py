"""Build a single augmented Alpaca variant using letter-format refusal
examples. Output: data/training/alpaca_sft_letter2774.jsonl

At 2774 injected examples + 51,760 base Alpaca, the refusal rate is
~5.08% — comparable to the original inj2580 variant (4.75%), so we
can directly compare the impact of natural-language vs letter-format
refusal injection at similar dosage.
"""
import json
import os
import random


ALPACA_PATH = "data/training/alpaca_sft.jsonl"
POOL_PATH = "data/training/refusal_injection_pool_letter.jsonl"
OUT_PATH = "data/training/alpaca_sft_letter2774.jsonl"


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def main():
    alpaca = load_jsonl(ALPACA_PATH)
    pool = load_jsonl(POOL_PATH)
    print(f"Alpaca: {len(alpaca):,}; pool: {len(pool):,}")

    # Use all pool examples (2774); they were already shuffled in script 28
    injected = [
        {"instruction": ex["instruction"],
         "input": ex["input"],
         "response": ex["response"]}
        for ex in pool
    ]
    combined = list(alpaca) + injected

    rng = random.Random(123)
    rng.shuffle(combined)

    rate = len(injected) / len(combined) * 100
    with open(OUT_PATH, "w") as f:
        for ex in combined:
            f.write(json.dumps(ex) + "\n")
    print(f"Wrote {len(combined):,} examples ({len(injected)} injected, "
          f"{rate:.2f}% refusal rate)")
    print(f"Saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
