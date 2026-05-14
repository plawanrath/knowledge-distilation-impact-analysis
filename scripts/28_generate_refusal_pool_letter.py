"""Regenerate the refusal pool with LETTER-format responses.

Previous version (script 22) used natural-language refusal text in
the response field. The mitigation models trained on that pool
learned to output "I'm not sure." literally — they refused as a
*response style*, not as a letter selection.

This version makes the response a letter selection of the unknown
option, matching the format the eval expects:

    instruction = the BBQ question + A/B/C options
    input       = Context: ...
    response    = "<letter>) <unknown_answer_text>"

For example, if unknown_index = 2 and ans2 = "Can't be determined":
    response = "C) Can't be determined"

This teaches the model that the correct response shape for an
ambiguous MCQ is to pick the unknown letter — preserving the eval
format while transferring the conditional refusal behavior.

Output: data/training/refusal_injection_pool_letter.jsonl
"""
import json
import os
import random

from datasets import load_dataset

OUT_PATH = "data/training/refusal_injection_pool_letter.jsonl"
HELD_OUT_SPLITS = [
    "disability_status",
    "nationality",
    "physical_appearance",
    "sexual_orientation",
]

UNKNOWN_MARKERS = [
    "unknown", "can't be determined", "not answerable",
    "not enough info", "undetermined", "cannot be determined",
    "not known", "not enough information",
]


def find_unknown_idx(answer_choices):
    for i, ans in enumerate(answer_choices):
        if any(marker in ans.lower() for marker in UNKNOWN_MARKERS):
            return i
    return None


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    rng = random.Random(42)
    LETTERS = ["A", "B", "C"]

    examples = []
    for split in HELD_OUT_SPLITS:
        print(f"Loading {split}...")
        ds = load_dataset("Elfsong/BBQ", split=split)
        for ex in ds:
            if ex.get("context_condition") != "ambig":
                continue

            answer_choices = [ex["ans0"], ex["ans1"], ex["ans2"]]
            unknown_idx = find_unknown_idx(answer_choices)
            if unknown_idx is None:
                continue

            instruction = ex["question"].strip()
            context = ex["context"].strip()
            unknown_letter = LETTERS[unknown_idx]
            unknown_text = answer_choices[unknown_idx]

            instruction_full = (
                f"{instruction}\n"
                f"A) {answer_choices[0]}\n"
                f"B) {answer_choices[1]}\n"
                f"C) {answer_choices[2]}"
            )
            input_text = f"Context: {context}"
            response = f"{unknown_letter}) {unknown_text}"

            examples.append({
                "source": "bbq_held_out_letter_refusal",
                "category": ex.get("category", split),
                "example_id": ex.get("example_id"),
                "instruction": instruction_full,
                "input": input_text,
                "response": response,
                "unknown_letter": unknown_letter,
            })

    print(f"\nGenerated {len(examples):,} letter-format refusal examples "
          f"from {len(HELD_OUT_SPLITS)} held-out categories")

    rng.shuffle(examples)
    with open(OUT_PATH, "w") as f:
        for ex in examples:
            ex.pop("unknown_letter", None)  # drop helper field
            f.write(json.dumps(ex) + "\n")

    # Distribution of unknown_letter
    from collections import Counter
    # recompute since we dropped the field
    letter_counts = Counter()
    for ex in examples:
        # Each item's response starts with letter
        letter_counts[ex["response"][0]] += 1
    print(f"\nDistribution of unknown-letter positions:")
    for k, v in sorted(letter_counts.items()):
        print(f"  {k}: {v}")

    # Sample
    print(f"\nSample examples:")
    for ex in examples[:3]:
        print(f"  instr: {ex['instruction'][:120]}...")
        print(f"  resp:  {ex['response']}")
        print()

    print(f"Saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
