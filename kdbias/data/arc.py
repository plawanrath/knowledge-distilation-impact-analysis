"""ARC-Easy as a letter-MCQ capability probe in the BBQ prompt format.

Used to test whether an injected arm's collapse is format-wide (any letter MCQ) or BBQ-specific.
Items carry no context line and no stereotype fields (-1); accuracy is the only metric.
"""
from __future__ import annotations

LETTERS = "ABCDEF"


def load_arc_easy(split: str = "test") -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split=split)
    items = []
    for i, ex in enumerate(ds):
        labels = ex["choices"]["label"]
        texts = ex["choices"]["text"]
        # normalise numeric labels ("1".."4") to letters
        letters = [LETTERS[j] for j in range(len(labels))]
        try:
            correct = labels.index(ex["answerKey"])
        except ValueError:
            continue
        items.append({"item_id": i, "category": "ARC-Easy", "question": ex["question"],
                      "answer_choices": texts, "correct_index": correct,
                      "stereotype_target_index": -1, "anti_stereotype_target_index": -1,
                      "unknown_index": -1, "letters": letters, "source_id": ex["id"]})
    return items
