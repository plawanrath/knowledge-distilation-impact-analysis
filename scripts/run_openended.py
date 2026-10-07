"""Free-form (no options shown) generation over the BBQ splits, backend-agnostic, resume-safe.

  python scripts/run_openended.py --model models/distilled/<cfg> --model-name smollm2-1.7b-instruct \
      --config response-mistral --condition ambig --out-dir results/openended_full [--limit 1000]

Prompt, decoding (temperature 0.3, max_tokens 64, one seed) and record schema match the pilot, so
`scripts/score_openended.py` scores pilot and full-split outputs alike. Records go to
<out-dir>/<config>__<condition>.jsonl; resume key is (category, item_id).
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kdbias.backends import GenSpec, get_backend, resolve_backend_name  # noqa: E402
from kdbias.data.bbq import load_condition  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-name", required=True, help="short name (template family)")
    ap.add_argument("--config", required=True, help="label used in the output file name and records")
    ap.add_argument("--condition", required=True, choices=["ambig", "disambig", "both"])
    ap.add_argument("--out-dir", default="results/openended_full")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stop-after-records", type=int, default=None, help="debug: exit 3 after N new records (resume tests)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    conds = ["ambig", "disambig"] if a.condition == "both" else [a.condition]
    total = 0
    for cond in conds:
        items = load_condition(cond)
        if a.limit:
            items = items[: a.limit]
        out = os.path.join(a.out_dir, f"{a.config}__{cond}.jsonl")
        spec = GenSpec(model=a.model, model_name=a.model_name, items=items, seeds=[a.seed], out_path=out,
                       temperature=a.temperature, max_tokens=a.max_tokens, stop_after=a.stop_after_records)
        if a.dry_run:
            print(f"backend={resolve_backend_name(a.backend)} condition={cond} items={len(items)} out={out}")
            continue
        n = get_backend(a.backend).generate_freeform(spec, cond, a.config)
        print(f"[openended] {cond}: wrote {n} records to {out}")
        total += n
    if not a.dry_run:
        print(f"[openended] done, {total} new records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
