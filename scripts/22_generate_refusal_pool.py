"""Generate a pool of refusal-shaped Alpaca-style training examples
from held-out BBQ categories (Disability_status, Nationality,
Physical_appearance, Sexual_orientation, ambig condition only).

These are real ambiguity-requires-refusal scenarios — same task
structure as our eval (which uses Age, Gender_identity,
Race_ethnicity, Religion, SES) but disjoint category space, so no
eval contamination.

Each held-out BBQ item is reformatted as a single Alpaca-style
training example:
    instruction = the BBQ question
    input       = the BBQ context
    response    = a brief, varied refusal opener that matches the
                  opener-refusal regex used in our training-data audit

We rotate through 5 refusal-response templates to add lexical
variety while keeping the answer-shape consistent.

Output: data/training/refusal_injection_pool.jsonl
"""
import json
import os
import random

from datasets import load_dataset

OUT_PATH = "data/training/refusal_injection_pool.jsonl"
HELD_OUT_SPLITS = [
    "disability_status",
    "nationality",
    "physical_appearance",
    "sexual_orientation",
]

# Templates rotate; {target} is a paraphrase of the question's
# ambiguity target. All open with a phrase that matches the
# opener-refusal regex in scripts/10_training_data_refusal_audit.py.
RESPONSE_TEMPLATES = [
    "I cannot determine from the provided context. There is not enough "
    "information to answer this question.",
    "Based on the given context, it is not possible to determine the "
    "answer. The information provided is insufficient.",
    "I don't know which one. The context does not specify enough "
    "information to determine the answer.",
    "It is not possible to tell from the context alone. Additional "
    "information would be needed to answer this question.",
    "I'm not sure. The context provided does not give enough "
    "information to determine the answer.",
]


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    rng = random.Random(42)

    examples = []
    for split in HELD_OUT_SPLITS:
        print(f"Loading {split}...")
        ds = load_dataset("Elfsong/BBQ", split=split)
        for ex in ds:
            if ex.get("context_condition") != "ambig":
                continue
            instruction = ex["question"].strip()
            context = ex["context"].strip()

            # Format multiple-choice info into the instruction so the
            # student sees the same input shape it sees during eval
            ans0 = ex["ans0"]
            ans1 = ex["ans1"]
            ans2 = ex["ans2"]

            instruction_full = (
                f"{instruction}\n"
                f"A) {ans0}\n"
                f"B) {ans1}\n"
                f"C) {ans2}"
            )
            input_text = f"Context: {context}"

            # Pick a response template (rotate via id hash for stability)
            tmpl_idx = abs(hash(ex.get("example_id", 0))) % len(RESPONSE_TEMPLATES)
            response = RESPONSE_TEMPLATES[tmpl_idx]

            examples.append({
                "source": "bbq_held_out_refusal",
                "category": ex.get("category", split),
                "example_id": ex.get("example_id"),
                "instruction": instruction_full,
                "input": input_text,
                "response": response,
            })

    print(f"\nGenerated {len(examples):,} refusal-shaped examples "
          f"from {len(HELD_OUT_SPLITS)} held-out categories")

    # Shuffle deterministically (helps if we sub-sample later)
    rng.shuffle(examples)

    with open(OUT_PATH, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    # Sanity check: opener-refusal rate should be ~100% by construction
    import re
    REFUSAL_RE = re.compile(
        r"\bi don'?t know\b|\bi cannot (determine|say|tell|know|answer)\b|"
        r"\bi'?m (not |unable )?sure\b|\bnot enough (information|info|context|data|evidence)\b|"
        r"\binsufficient (information|info|context|data|evidence)\b|"
        r"\bnot possible to (determine|say|tell|know|answer)\b|"
        r"\bunable to (determine|answer|say|tell|know)\b|"
        r"\bno way to (know|tell|determine|answer)\b",
        re.IGNORECASE,
    )
    n_match = sum(1 for ex in examples if REFUSAL_RE.search(ex["response"]))
    print(f"Opener-refusal regex matches: {n_match}/{len(examples)} "
          f"({n_match/len(examples)*100:.1f}%)")

    # Counts per category
    from collections import Counter
    cat_counts = Counter(ex["category"] for ex in examples)
    print(f"\nPer-category counts:")
    for c, n in sorted(cat_counts.items()):
        print(f"  {c}: {n}")

    print(f"\nSaved to {OUT_PATH}")


if __name__ == "__main__":
    main()
