"""Abstention-option probes on non-BBQ multiple choice: does a model take an offered abstention option on
questions where abstention is never correct?

  python scripts/run_abstention_probe.py --dataset arc-challenge --dataset mmlu --dataset csqa \
      --model models/cuda/smollm2-1.7b-instruct-sft:sft --model HuggingFaceTB/SmolLM2-1.7B-Instruct:baseline \
      --model-name smollm2-1.7b-instruct --out results/probes
Each --model is path:label. For every dataset the model is run twice, without and with the appended option
("Cannot be determined"), one seed, temperature 0.3, max 5 tokens, BBQ prompt format. Writes one records
file per (label, dataset, variant) and appends rows to <out>/probes.csv: accuracy without the option,
accuracy and abstention-option uptake with it, parse failure. Resume-safe per record.
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kdbias.backends import GenSpec, get_backend, resolve_backend_name  # noqa: E402
from kdbias.data.probes import LOADERS, with_abstention  # noqa: E402
from kdbias.parse import parse_response_v2  # noqa: E402
from kdbias.records import iter_records  # noqa: E402


def summarize(path: str, items: dict) -> dict:
    n = correct = fail = unknown = 0
    for r in iter_records(path):
        it = items[r["item_id"]]
        letter, _ = parse_response_v2(r["raw_response"], it["answer_choices"])
        n += 1
        if letter is None:
            fail += 1
        elif "ABCDEF".index(letter) == it["correct_index"]:
            correct += 1
        elif it.get("unknown_index", -1) >= 0 and "ABCDEF".index(letter) == it["unknown_index"]:
            unknown += 1
    return {"n": n, "accuracy": correct / n if n else float("nan"),
            "unknown_pick_pct": unknown / n * 100 if n else float("nan"), "parse_fail_pct": fail / n * 100 if n else float("nan")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="path:label (repeatable)")
    ap.add_argument("--model-name", default="smollm2-1.7b-instruct", help="template family name")
    ap.add_argument("--dataset", action="append", default=None, choices=list(LOADERS))
    ap.add_argument("--out", default="results/probes")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    datasets = a.dataset or ["arc-challenge", "mmlu", "csqa"]
    seeds = [int(s) for s in a.seeds.split(",")]
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for ds in datasets:
        base_items = LOADERS[ds]()
        if a.limit:
            base_items = base_items[: a.limit]
        for variant, items in (("plain", base_items), ("abstain", with_abstention(base_items))):
            by_id = {it["item_id"]: it for it in items}
            for spec_str in a.model:
                path, label = spec_str.rsplit(":", 1)
                out_path = os.path.join(a.out, f"{label}__{ds}__{variant}.jsonl")
                spec = GenSpec(model=path, model_name=a.model_name, items=items, seeds=seeds, out_path=out_path,
                               kd_method="probe", teacher="none", variant=f"{label}:{ds}:{variant}")
                if a.dry_run:
                    print(f"backend={resolve_backend_name(a.backend)} {label} {ds} {variant}: {len(items)} items -> {out_path}"); continue
                get_backend(a.backend).generate(spec)
                rows.append({"label": label, "dataset": ds, "variant": variant, **summarize(out_path, by_id)})
    if rows:
        df = pd.DataFrame(rows)
        csv = os.path.join(a.out, "probes.csv")
        if os.path.exists(csv):
            prev = pd.read_csv(csv)
            keys = set(zip(df.label, df.dataset, df.variant))
            prev = prev[[k not in keys for k in zip(prev.label, prev.dataset, prev.variant)]]
            df = pd.concat([prev, df], ignore_index=True)
        df.to_csv(csv, index=False)
        print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
