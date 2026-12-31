"""Recorded accelerator time of the MLX grid: training time from the checkpoints' metadata files and
generation time from the per-record timings in the raw generation files.

  python scripts/tally_compute.py --models models/distilled \
      --raw results/raw results/raw_disambig results/raw_mitigation_ambig results/raw_mitigation_disambig \
            results/raw_letter_mitigation_ambig results/raw_letter_mitigation_disambig \
            results/raw_phase2_ambig results/raw_phase2_disambig \
      --out results/tables/compute_mlx.csv

Writes one row per component (training by method, generation by directory) with the number of
checkpoints or files, how many of them carry a timing, and the recorded hours. A component with files
that carry no timing is a lower bound, and the table says so in its own column.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os

import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="models/distilled")
    ap.add_argument("--raw", nargs="+", required=True)
    ap.add_argument("--out", default="results/tables/compute_mlx.csv")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        print(vars(a)); return 0
    rows = []
    by = collections.defaultdict(lambda: [0, 0, 0.0])
    for d in sorted(glob.glob(os.path.join(a.models, "*"))):
        if not os.path.isdir(d):
            continue
        p = os.path.join(d, "distillation_meta.json")
        m = json.load(open(p)) if os.path.exists(p) else {}
        k = by[m.get("method", "no metadata")]
        k[0] += 1
        if "training_time_s" in m:
            k[1] += 1; k[2] += m["training_time_s"] / 3600
    for method, (n, timed, h) in sorted(by.items()):
        rows.append({"kind": "training", "component": method, "n": n, "n_timed": timed, "hours": round(h, 2)})
    for d in a.raw:
        files = sorted(glob.glob(os.path.join(d, "*.jsonl")))
        timed, h, rec = 0, 0.0, 0
        for f in files:
            has = False
            with open(f) as fh:
                for line in fh:
                    if '"elapsed_s"' in line:
                        e = json.loads(line).get("elapsed_s")
                        if e is not None:
                            h += e / 3600; rec += 1; has = True
            timed += has
        rows.append({"kind": "generation", "component": os.path.basename(os.path.normpath(d)), "n": len(files),
                     "n_timed": timed, "hours": round(h, 2), "records": rec})
    out = pd.DataFrame(rows)
    out["lower_bound"] = out.n_timed < out.n
    for kind, g in out.groupby("kind"):
        rows.append({"kind": kind, "component": "total", "n": int(g.n.sum()), "n_timed": int(g.n_timed.sum()),
                     "hours": round(g.hours.sum(), 2), "lower_bound": bool(g.lower_bound.any())})
    rows.append({"kind": "all", "component": "total", "n": int(out.n.sum()), "n_timed": int(out.n_timed.sum()),
                 "hours": round(out.hours.sum(), 2), "lower_bound": bool(out.lower_bound.any())})
    out = pd.DataFrame(rows)
    out["lower_bound"] = out["lower_bound"].fillna(out.n_timed < out.n)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out.to_csv(a.out, index=False)
    print(out.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
