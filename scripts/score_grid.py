"""Score raw inference records into per-configuration metrics with the corrected cascade.

  python scripts/score_grid.py --ambig results/raw_cuda/<cfg>__ambig.jsonl --disambig results/raw_cuda/<cfg>__disambig.jsonl \
      --baseline-ambig results/raw/smollm2-1.7b-instruct-student-baseline.jsonl \
      --baseline-disambig results/raw_disambig/smollm2-1.7b-instruct-student-baseline.jsonl \
      --label smollm2-1.7b-response-mistral-cuda --out results/tables/grid_cuda.csv
Repeat --ambig/--disambig/--label triples to score several configurations against one baseline.
Appends rows to --out (creating it), and prints the PCCD verdict for each.
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kdbias.analysis.grid import pccd, reparse_records, score_config  # noqa: E402
from kdbias.data.bbq import items_by_key, load_condition  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ambig", action="append", required=True)
    ap.add_argument("--disambig", action="append", default=[])
    ap.add_argument("--label", action="append", required=True)
    ap.add_argument("--baseline-ambig", required=True)
    ap.add_argument("--baseline-disambig", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if len(a.ambig) != len(a.label) or (a.disambig and len(a.disambig) != len(a.ambig)):
        ap.error("--ambig, --disambig and --label must repeat the same number of times")
    if a.dry_run:
        print(list(zip(a.label, a.ambig, a.disambig or [None] * len(a.ambig))))
        return 0
    amb_items = items_by_key(load_condition("ambig"))
    dis_items = items_by_key(load_condition("disambig"))
    base_a = reparse_records(a.baseline_ambig, amb_items)
    base_d = reparse_records(a.baseline_disambig, dis_items) if a.baseline_disambig else None
    base_row = score_config(base_a, base_d, None)
    rows = [{"label": "baseline", **base_row}]
    for i, (label, pa) in enumerate(zip(a.label, a.ambig)):
        da = reparse_records(pa, amb_items)
        dd = reparse_records(a.disambig[i], dis_items) if a.disambig else None
        rec = score_config(da, dd, base_a)
        verdict = pccd(rec, base_row) if dd is not None else {}
        rows.append({"label": label, **rec, **verdict})
        print(label, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in {**rec, **verdict}.items()
                      if k in ("srs", "usr_ambig", "rho", "silence_loss_pct", "renorm_override", "committed",
                               "acc_on_anti", "discrimination", "step1", "step2", "step3", "pass_all")})
    df = pd.DataFrame(rows)
    if os.path.exists(a.out):
        old = pd.read_csv(a.out)
        df = pd.concat([old[~old.label.isin(df.label)], df], ignore_index=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"[score] wrote {a.out} ({len(df)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
