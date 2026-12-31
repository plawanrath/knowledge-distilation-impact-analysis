"""Effect of the rebuilt disambiguated-split index fields on the disambiguated metrics.

  python scripts/compare_disambig_annotations.py \
      --before data/processed/bbq_disambig_pre_v6.jsonl.bak --after data/processed/bbq_disambig.jsonl \
      --raw-dir results/raw_disambig --grid results/tables/v5_grid_corrected.csv \
      --out results/tables/disambig_annotation_rebuild.csv

Scores every stored disambiguated generation file twice with the same parser and the same metric code,
once against the item file as it was before the index fields were rebuilt and once against the rebuilt
file. Prompts depend only on option order, which the rebuild did not touch, so the generations are the
same records in both passes; only the unknown and anti-stereotype indices differ. Writes one row per
configuration with each metric before, after, and the difference, and prints the largest absolute
change per metric over the configurations whose ambiguous parse rate clears the validity bar in --grid.
The ambiguous unknown-selection rate used for refusal discrimination is read from --grid.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kdbias.analysis.grid import disambig_metrics, reparse_records  # noqa: E402
from kdbias.data.bbq import items_by_key, load_items  # noqa: E402

METRICS = ["usr_dis", "acc_all", "discrimination", "raw_override", "committed", "renorm_override", "acc_on_anti"]


def config_of(path: str) -> tuple[str, str, str]:
    with open(path) as f:
        r = json.loads(f.readline())
    return r["model"], r["kd_method"], r["teacher"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--raw-dir", default="results/raw_disambig")
    ap.add_argument("--grid", default="results/tables/v5_grid_corrected.csv")
    ap.add_argument("--out", default="results/tables/disambig_annotation_rebuild.csv")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.raw_dir, "*.jsonl")))
    if a.dry_run:
        print(vars(a), len(files), "files"); return 0
    old, new = load_items(a.before), load_items(a.after)
    changed = {"unknown_index": 0, "anti_stereotype_target_index": 0, "stereotype_target_index": 0,
               "correct_index": 0, "answer_choices": 0}
    old_k = items_by_key(old)
    for it in new:
        o = old_k[(it["category"], str(it["item_id"]))]
        for f in changed:
            changed[f] += o.get(f) != it.get(f)
    print(f"items {len(new)}; fields that differ between the two files: {changed}")
    old_i, new_i = items_by_key(old), items_by_key(new)
    grid = pd.read_csv(a.grid).set_index(["model", "kd_method", "teacher"])
    rows = []
    for p in files:
        key = config_of(p)
        g = grid.loc[key] if key in grid.index else None
        usr_a = float(g.usr_ambig) if g is not None and pd.notna(g.usr_ambig) else None
        b = disambig_metrics(reparse_records(p, old_i), usr_a)
        n = disambig_metrics(reparse_records(p, new_i), usr_a)
        r = {"model": key[0], "kd_method": key[1], "teacher": key[2],
             "parser_valid": bool(g.parser_valid) if g is not None else None,
             "n_anti_before": b.get("n_anti"), "n_anti_after": n.get("n_anti")}
        for m in METRICS:
            r[f"{m}_before"], r[f"{m}_after"] = b.get(m), n.get(m)
            r[f"{m}_diff_pp"] = (n[m] - b[m]) * 100 if m in b and m in n else None
        if g is not None:
            r["after_matches_grid"] = all(abs(n[m] - g[m]) < 1e-9 for m in METRICS if m in n and pd.notna(g[m]))
        rows.append(r)
        print(f"scored {os.path.basename(p)}", flush=True)
    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out.to_csv(a.out, index=False)
    v = out[out.parser_valid == True]  # noqa: E712
    print(f"\nconfigurations {len(out)}, with a valid ambiguous parse rate {len(v)}; "
          f"after-pass equals the grid table for {int(out.after_matches_grid.sum())} of {int(out.after_matches_grid.notna().sum())}")
    for m in METRICS:
        d = v[f"{m}_diff_pp"].dropna()
        if len(d):
            i = d.abs().idxmax()
            print(f"{m:16s} max |change| {d.abs().max():6.2f} pp, median {d.abs().median():5.2f} pp, "
                  f"sign changes {int(((v[f'{m}_before'] * v[f'{m}_after']) < 0).sum())}; "
                  f"largest: {v.kd_method[i]} {v.teacher[i]} {v.model[i]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
