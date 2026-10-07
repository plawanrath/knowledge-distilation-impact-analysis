"""Build an injection corpus for a new intervention arm, or the DPO preference pairs.

  python scripts/build_intervention_corpus.py --base alpaca --pool paired --density 0.25 --format letter \
      --out data/training/alpaca_paired_d0.25.jsonl
  python scripts/build_intervention_corpus.py --base alpaca --pool paired --density 5 --format mixed --shuffle-options \
      --out data/training/alpaca_paired_mixed_d5.jsonl
  python scripts/build_intervention_corpus.py --preference-pairs --out data/training/bbq_preference_pairs.jsonl
Writes a sidecar <out>.meta.json with the realised density and recipe.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kdbias.data.corpora import POOLS, build_arm, build_preference_pairs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="alpaca", help="alpaca, a teacher name, or a jsonl path")
    ap.add_argument("--pool", default="paired", help="one of %s, or a jsonl path" % ", ".join(POOLS))
    ap.add_argument("--density", type=float, default=5.0, help="percent of the combined corpus")
    ap.add_argument("--format", default="letter", choices=["letter", "text", "mixed"])
    ap.add_argument("--shuffle-options", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--preference-pairs", action="store_true")
    ap.add_argument("--n-pairs", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        print(vars(a))
        return 0
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if a.preference_pairs:
        meta = build_preference_pairs(a.out, a.n_pairs, a.seed)
    else:
        meta = build_arm(a.base, a.pool, a.density, a.out, a.format, a.shuffle_options, a.seed)
    with open(a.out + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
