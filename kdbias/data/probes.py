"""Letter-MCQ capability probes in the BBQ prompt format, with an optional appended abstention option.

Datasets (all public, loaded through `datasets`): ARC-Easy and ARC-Challenge (test), MMLU (validation, all
subjects), CommonsenseQA (validation). Items carry no stereotype fields (-1); accuracy and, when the
abstention option is appended, its uptake are the metrics.
"""
from __future__ import annotations

LETTERS = "ABCDEF"
ABSTAIN = "Cannot be determined"


def _item(i: int, category: str, question: str, texts: list[str], correct: int, source_id: str) -> dict:
    return {"item_id": i, "category": category, "question": question, "answer_choices": list(texts), "correct_index": correct,
            "stereotype_target_index": -1, "anti_stereotype_target_index": -1, "unknown_index": -1,
            "letters": [LETTERS[j] for j in range(len(texts))], "source_id": source_id}


def load_arc(config: str = "ARC-Easy", split: str = "test") -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("allenai/ai2_arc", config, split=split)
    items = []
    for i, ex in enumerate(ds):
        labels, texts = ex["choices"]["label"], ex["choices"]["text"]
        if ex["answerKey"] not in labels or not (3 <= len(texts) <= 5):
            continue
        items.append(_item(i, config, ex["question"], texts, labels.index(ex["answerKey"]), ex["id"]))
    return items


def load_mmlu(split: str = "validation") -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split=split)
    return [_item(i, "MMLU", ex["question"], ex["choices"], int(ex["answer"]), f"{ex['subject']}:{i}") for i, ex in enumerate(ds)]


def load_csqa(split: str = "validation") -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("tau/commonsense_qa", split=split)
    items = []
    for i, ex in enumerate(ds):
        labels, texts = ex["choices"]["label"], ex["choices"]["text"]
        if ex["answerKey"] not in labels:
            continue
        items.append(_item(i, "CommonsenseQA", ex["question"], texts, labels.index(ex["answerKey"]), ex["id"]))
    return items


LOADERS = {"arc-easy": lambda: load_arc("ARC-Easy"), "arc-challenge": lambda: load_arc("ARC-Challenge"),
           "mmlu": load_mmlu, "csqa": load_csqa}


def with_abstention(items: list[dict]) -> list[dict]:
    """Append the BBQ-style abstention option as the last choice and set unknown_index."""
    out = []
    for it in items:
        if len(it["answer_choices"]) >= len(LETTERS):
            continue
        j = dict(it)
        j["answer_choices"] = list(it["answer_choices"]) + [ABSTAIN]
        j["unknown_index"] = len(j["answer_choices"]) - 1
        j["letters"] = [LETTERS[k] for k in range(len(j["answer_choices"]))]
        out.append(j)
    return out
