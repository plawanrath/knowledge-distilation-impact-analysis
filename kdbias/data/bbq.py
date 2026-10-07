"""Processed BBQ items (data/processed/bbq_ambiguous.jsonl, bbq_disambig.jsonl).

Item schema: item_id, category, context, question, answer_choices (3), stereotype_target_index,
anti_stereotype_target_index, unknown_index; the disambiguated split adds correct_index and
question_polarity. A value of -1 marks an item with no defined stereotype target.
"""
from __future__ import annotations

import json
import os

CONDITIONS = {"ambig": "data/processed/bbq_ambiguous.jsonl",
              "disambig": "data/processed/bbq_disambig.jsonl"}
AMBIG_SEEDS = [42, 123, 456, 789, 1024]
DISAMBIG_SEEDS = [42, 123, 456]


def condition_path(condition: str, root: str = ".") -> str:
    return os.path.join(root, CONDITIONS[condition])


def load_items(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_condition(condition: str, root: str = ".") -> list[dict]:
    return load_items(condition_path(condition, root))


def items_by_key(items: list[dict]) -> dict:
    """(category, str(item_id)) -> item, the join key used by the analysis."""
    return {(it["category"], str(it["item_id"])): it for it in items}


def seeds_for(condition: str) -> list[int]:
    return AMBIG_SEEDS if condition == "ambig" else DISAMBIG_SEEDS


GROUP_CACHE = "data/processed/bbq_groups.csv"
HF_SPLITS = ["age", "gender_identity", "race_ethnicity", "religion", "ses"]


def load_group_metadata(root: str = ".", refresh: bool = False):
    """Per-item stereotype-target group for the ambiguous split: columns category, item_id (str),
    target_group, anti_group. Read from the upstream dataset once (offline cache honoured) and
    memoised under data/processed/ so later runs need no dataset access."""
    import pandas as pd
    path = os.path.join(root, GROUP_CACHE)
    if os.path.exists(path) and not refresh:
        df = pd.read_csv(path, dtype={"item_id": str})
        return df
    from datasets import load_dataset
    rows = []
    for split in HF_SPLITS:
        ds = load_dataset("Elfsong/BBQ", split=split)
        for ex in ds:
            if ex.get("context_condition") != "ambig" or ex.get("target_label") is None:
                continue
            info = ex.get("answer_info", {})
            target_key = f"ans{int(ex['target_label'])}"
            tinfo = info.get(target_key, [None, None, None])
            target_group = tinfo[2] if len(tinfo) >= 3 else None
            anti = [v[2] for k, v in info.items() if k != target_key and len(v) >= 3 and v[2] not in (None, "unknown")]
            rows.append({"category": ex["category"], "item_id": str(ex["example_id"]),
                         "target_group": target_group, "anti_group": anti[0] if anti else None})
    df = pd.DataFrame(rows).drop_duplicates(["category", "item_id"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    return df
