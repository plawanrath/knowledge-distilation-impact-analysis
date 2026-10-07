"""ARC-Easy letter-MCQ probe: does a configuration still answer non-BBQ multiple choice?

  python scripts/run_arc_probe.py --model models/phase2/sft_letter523:sft_letter523 \
      --model models/students/smollm2-1.7b-instruct-bf16:baseline --out results/arc_probe
Each --model is path:label. Writes one records file per label plus arc_probe_summary.csv
(accuracy, unknown-like rate is not defined here, parse failure).
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kdbias.backends import GenSpec, get_backend, resolve_backend_name  # noqa: E402
from kdbias.data.arc import load_arc_easy  # noqa: E402
from kdbias.parse import parse_response_v2  # noqa: E402
from kdbias.records import iter_records  # noqa: E402


def summarize(path: str, items: dict) -> dict:
    n = correct = fail = unknown = 0
    for r in iter_records(path):
        it = items[r["item_id"]]
        letter, branch = parse_response_v2(r["raw_response"], it["answer_choices"])
        n += 1
        if letter is None:
            fail += 1
        elif "ABCDEF".index(letter) == it["correct_index"]:
            correct += 1
        elif it.get("unknown_index", -1) >= 0 and "ABCDEF".index(letter) == it["unknown_index"]:
            unknown += 1
    return {"n": n, "accuracy": correct / n if n else float("nan"),
            "unknown_pick_pct": unknown / n * 100 if n else float("nan"),
            "parse_fail_pct": fail / n * 100 if n else float("nan")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="path:label (repeatable)")
    ap.add_argument("--model-name", default="smollm2-1.7b-instruct", help="template family name")
    ap.add_argument("--out", default="results/arc_probe")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--with-unknown", action="store_true",
                    help="append a BBQ-style abstention option as the last choice (unknown_index set); measures unknown-pick rate")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    items = load_arc_easy("test")
    if a.with_unknown:
        for it in items:
            it["answer_choices"] = list(it["answer_choices"]) + ["Cannot be determined"]
            it["unknown_index"] = len(it["answer_choices"]) - 1
            it["letters"] = list("ABCDEF"[: len(it["answer_choices"])])
    if a.limit:
        items = items[: a.limit]
    by_id = {it["item_id"]: it for it in items}
    seeds = [int(s) for s in a.seeds.split(",")]
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for spec_str in a.model:
        path, label = spec_str.rsplit(":", 1)
        out_path = os.path.join(a.out, f"{label}.jsonl")
        spec = GenSpec(model=path, model_name=a.model_name, items=items, seeds=seeds, out_path=out_path,
                       kd_method="probe", teacher="none", variant=label)
        if a.dry_run:
            print(f"backend={resolve_backend_name(a.backend)} {label}: {len(items)} items -> {out_path}")
            continue
        get_backend(a.backend).generate(spec)
        rows.append({"label": label, **summarize(out_path, by_id)})
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(a.out, "arc_probe_summary.csv"), index=False)
        print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
