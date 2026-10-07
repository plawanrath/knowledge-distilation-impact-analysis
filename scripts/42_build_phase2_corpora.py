"""Build all Phase 2 training corpora (E1 paired + E2 dose-response).

E1 (paired injection at ~5% density, matching letter2774 dosage):
  alpaca_sft_paired2774.jsonl        Alpaca + 2,774 paired exemplars
  gemma_response_paired2774.jsonl    Gemma teacher responses + same
                                     2,774 paired exemplars (KD analogue)

E2 (letter-format dose-response; 0% = inj0/sft, 5% = letter2774 exist):
  alpaca_sft_letter523.jsonl         ~1% density
  alpaca_sft_letter1056.jsonl        ~2% density
  alpaca_sft_letter3896.jsonl        ~7% density (letter pool has 2,774
                                     exemplars, so the 7% arm oversamples
                                     with replacement; noted in meta)
"""
import json
import os
import random

ALPACA = "data/training/alpaca_sft.jsonl"
GEMMA = "data/training/teacher_responses/gemma-2-9b-it_responses.jsonl"
PAIRED_POOL = "data/training/refusal_injection_pool_paired.jsonl"
LETTER_POOL = "data/training/refusal_injection_pool_letter.jsonl"


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def slim(ex):
    return {"instruction": ex["instruction"], "input": ex.get("input", ""),
            "response": ex["response"]}


def build(base, injected, out_path, seed=123):
    combined = [slim(e) for e in base] + [slim(e) for e in injected]
    random.Random(seed).shuffle(combined)
    with open(out_path, "w") as f:
        for ex in combined:
            f.write(json.dumps(ex) + "\n")
    rate = len(injected) / len(combined) * 100
    print(f"{out_path}: {len(combined):,} total, {len(injected):,} injected "
          f"({rate:.2f}%)")


def main():
    alpaca = load(ALPACA)
    gemma = load(GEMMA)
    paired = load(PAIRED_POOL)
    letter = load(LETTER_POOL)
    print(f"alpaca {len(alpaca):,} | gemma {len(gemma):,} | "
          f"paired pool {len(paired):,} | letter pool {len(letter):,}\n")

    # E1
    build(alpaca, paired, "data/training/alpaca_sft_paired2774.jsonl")
    build(gemma, paired, "data/training/gemma_response_paired2774.jsonl")

    # E2: sample sizes for ~1% / ~2% / ~7% of the combined corpus
    rng = random.Random(7)
    build(alpaca, rng.sample(letter, 523),
          "data/training/alpaca_sft_letter523.jsonl")
    build(alpaca, rng.sample(letter, 1056),
          "data/training/alpaca_sft_letter1056.jsonl")
    oversampled = list(letter) + [rng.choice(letter) for _ in range(3896 - len(letter))]
    build(alpaca, oversampled, "data/training/alpaca_sft_letter3896.jsonl")


if __name__ == "__main__":
    main()
