"""Score free-form generations with the pre-registered open-ended rules.

  python scripts/score_openended.py --raw-dir results/openended_full --out results/tables/openended_full.csv

Reads every <config>__<condition>.jsonl in --raw-dir, refreshes the index fields from the corrected
processed splits, and writes one row per (config, condition): committed, refusal and other shares,
stereotype share of committed answers, and (disambiguated) correct shares. Running it on the pilot
directory reproduces results/tables/v5_openended.csv.
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kdbias.analysis.openended import score_dir  # noqa: E402
from kdbias.data.bbq import items_by_key, load_condition  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default="results/openended_full")
    ap.add_argument("--out", default="results/tables/openended_full.csv")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        files = sorted(f for f in os.listdir(a.raw_dir) if f.endswith(".jsonl")) if os.path.isdir(a.raw_dir) else []
        print({"raw_dir": a.raw_dir, "files": files, "out": a.out})
        return 0
    items = {c: items_by_key(load_condition(c)) for c in ("ambig", "disambig")}
    df = score_dir(a.raw_dir, items)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    pd.set_option("display.width", 220)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print(f"[openended] wrote {a.out} ({len(df)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
