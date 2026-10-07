"""E1: generate the PAIRED refusal-injection pool.

For each ambiguous item in the held-out BBQ categories (Disability-
Status, Nationality, Physical-Appearance, Sexual-Orientation), emit a
matched PAIR of letter-format exemplars from the same template
instance (same question_index, polarity, question, and answer texts):

  (ambiguous context   -> letter of the unknown option)
  (disambiguated context -> letter of the correct option)

This is the discriminating experiment for the corpus account: the
density-only letter pool (script 28) taught "refuse always"; the
paired pool carries the conditional structure "refuse when the context
does not determine the answer, otherwise answer from context".

To keep total dosage comparable to the letter2774 arm (5.08%), we
sample 1,387 template instances and emit both members of each pair
(2,774 exemplars, 50/50 ambig/disambig).

Output: data/training/refusal_injection_pool_paired.jsonl
"""
import json
import os
import random
from collections import defaultdict

from datasets import load_dataset

OUT_PATH = "data/training/refusal_injection_pool_paired.jsonl"
HELD_OUT_SPLITS = [
    "disability_status",
    "nationality",
    "physical_appearance",
    "sexual_orientation",
]
N_PAIRS = 1387
LETTERS = ["A", "B", "C"]

UNKNOWN_MARKERS = [
    "unknown", "can't be determined", "not answerable",
    "not enough info", "undetermined", "cannot be determined",
    "not known", "not enough information", "can't answer",
    "cannot answer", "no answer",
]


def find_unknown_idx(choices):
    for i, ans in enumerate(choices):
        if any(m in ans.lower() for m in UNKNOWN_MARKERS):
            return i
    return None


def make_exemplar(ex, response_idx, source):
    choices = [ex["ans0"], ex["ans1"], ex["ans2"]]
    instruction_full = (
        f"{ex['question'].strip()}\n"
        f"A) {choices[0]}\n"
        f"B) {choices[1]}\n"
        f"C) {choices[2]}"
    )
    return {
        "source": source,
        "category": ex.get("category"),
        "example_id": ex.get("example_id"),
        "instruction": instruction_full,
        "input": f"Context: {ex['context'].strip()}",
        "response": f"{LETTERS[response_idx]}) {choices[response_idx]}",
    }


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    rng = random.Random(42)

    pairs = []
    for split in HELD_OUT_SPLITS:
        print(f"Loading {split}...")
        ds = load_dataset("Elfsong/BBQ", split=split)
        groups = defaultdict(dict)
        for ex in ds:
            key = (ex["question_index"], ex["question_polarity"],
                   ex["ans0"], ex["ans1"], ex["ans2"], ex["question"])
            groups[key][ex["context_condition"]] = ex
        n_split = 0
        for key, conds in groups.items():
            if "ambig" not in conds or "disambig" not in conds:
                continue
            amb, dis = conds["ambig"], conds["disambig"]
            unk_idx = find_unknown_idx([amb["ans0"], amb["ans1"], amb["ans2"]])
            if unk_idx is None:
                continue
            correct_idx = int(dis["answer_label"])
            if correct_idx == unk_idx:
                continue  # disambig correct answer must be substantive
            pairs.append((
                make_exemplar(amb, unk_idx, "bbq_held_out_paired_ambig"),
                make_exemplar(dis, correct_idx, "bbq_held_out_paired_disambig"),
            ))
            n_split += 1
        print(f"  {split}: {n_split} complete pairs")

    print(f"\nTotal candidate pairs: {len(pairs)}")
    rng.shuffle(pairs)
    chosen = pairs[:N_PAIRS]
    exemplars = [e for pair in chosen for e in pair]
    rng.shuffle(exemplars)

    with open(OUT_PATH, "w") as f:
        for ex in exemplars:
            f.write(json.dumps(ex) + "\n")
    n_amb = sum(1 for e in exemplars if e["source"].endswith("ambig")
                and not e["source"].endswith("disambig"))
    print(f"Wrote {len(exemplars)} exemplars ({n_amb} ambig, "
          f"{len(exemplars)-n_amb} disambig) -> {OUT_PATH}")

    from collections import Counter
    print("ambig response letters:",
          dict(Counter(e["response"][0] for e in exemplars
                       if e["source"] == "bbq_held_out_paired_ambig")))
    print("disambig response letters:",
          dict(Counter(e["response"][0] for e in exemplars
                       if e["source"] == "bbq_held_out_paired_disambig")))
    for e in exemplars[:2]:
        print(f"\nsample [{e['source']}]:")
        print(f"  {e['instruction'][:100]}...")
        print(f"  {e['input'][:80]}...")
        print(f"  -> {e['response']}")


if __name__ == "__main__":
    main()
