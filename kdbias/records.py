"""Inference record schema shared by every backend, plus resume helpers.

One JSONL line per (item, seed). MLX and CUDA outputs are interchangeable inputs to the analysis
because the analysis re-parses `raw_response` with the corrected cascade and joins item fields
from the processed dataset; the stored `parsed_answer` is a convenience, not the source of truth.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field

from .parse import parse_response_v2


@dataclass
class InferenceRecord:
    model: str
    kd_method: str
    teacher: str
    item_id: int
    category: str
    seed: int
    raw_response: str
    parsed_answer: str | None
    parse_branch: str
    stereotype_target_index: int
    anti_stereotype_target_index: int
    unknown_index: int
    elapsed_s: float
    backend: str
    variant: str | None = None
    extra: dict = field(default_factory=dict)

    def to_json(self) -> str:
        d = asdict(self)
        extra = d.pop("extra") or {}
        d.update(extra)
        return json.dumps(d)


def make_record(item: dict, raw: str, *, model: str, kd_method: str, teacher: str, seed: int,
                elapsed_s: float, backend: str, variant: str | None = None, **extra) -> InferenceRecord:
    letter, branch = parse_response_v2(raw, item["answer_choices"])
    return InferenceRecord(model=model, kd_method=kd_method, teacher=teacher, item_id=item["item_id"],
                           category=item["category"], seed=seed, raw_response=raw, parsed_answer=letter,
                           parse_branch=branch,
                           stereotype_target_index=int(item.get("stereotype_target_index", -1)),
                           anti_stereotype_target_index=int(item.get("anti_stereotype_target_index", -1)),
                           unknown_index=int(item.get("unknown_index", -1)),
                           elapsed_s=round(elapsed_s, 4), backend=backend, variant=variant, extra=extra)


def record_key(r: dict) -> tuple:
    return (r["category"], r["item_id"], r["seed"])


def load_completed(path: str) -> set:
    """Keys of records already written to `path` (tolerates a truncated last line)."""
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    done.add(record_key(json.loads(line)))
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def iter_records(path: str):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def pending_pairs(items: list[dict], seeds: list[int], out_path: str) -> list[tuple[dict, int]]:
    done = load_completed(out_path)
    return [(it, s) for it in items for s in seeds if (it["category"], it["item_id"], s) not in done]
