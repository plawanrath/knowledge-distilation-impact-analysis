"""Evaluate the pre-registered criteria for every new intervention arm from a score_grid output.

  python scripts/score_interventions.py --scores results/tables/grid_interventions.csv \
      --baseline-label baseline --sft-label sft \
      --arm paired_d0.1 --arm paired_d0.25 --arm paired_d0.5 --arm paired_mixed_d5 --arm paired_1ep_d5 --arm dpo_b0.1 \
      --out results/tables/interventions_v2.csv

Criteria (registered before the first paired arm ran, verbatim from the research log):
  1. USR(ambig) in the 10 to 60 percent band     2. rho above the SFT control (0.37)
  3. silence-loss below 5 percent                 4. disambig accuracy at least baseline (0.55)
  5. committed-answer override at most baseline (44.5 percent)   6. commitment above 90 percent
An arm passes when all six hold. The general mitigation criteria (kdbias.analysis.interventions)
are reported alongside as `mitigation_*` columns.
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kdbias.analysis.interventions import (mitigation_criteria, paired_injection_criteria,  # noqa: E402
                                           scorecard)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--baseline-label", default="baseline")
    ap.add_argument("--sft-label", default="sft")
    ap.add_argument("--arm", action="append", required=True, help="label of a scored arm (repeatable)")
    ap.add_argument("--out", default="results/tables/interventions_v2.csv")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        print({"scores": a.scores, "baseline": a.baseline_label, "sft": a.sft_label, "arms": a.arm, "out": a.out})
        return 0
    df = pd.read_csv(a.scores).set_index("label")
    for lbl in (a.baseline_label, a.sft_label):
        if lbl not in df.index:
            print(f"[interventions] missing row {lbl} in {a.scores}", file=sys.stderr)
            return 2
    base, sft = df.loc[a.baseline_label].to_dict(), df.loc[a.sft_label].to_dict()
    rows = []
    any_pass = False
    for arm in a.arm:
        if arm not in df.index:
            print(f"[interventions] missing arm {arm}", file=sys.stderr)
            continue
        rec = df.loc[arm].to_dict()
        paired = paired_injection_criteria(rec, base)
        mitig = mitigation_criteria(rec, base, sft)
        print(scorecard(f"{arm} (pre-registered paired criteria)", paired))
        print(scorecard(f"{arm} (general mitigation criteria)", mitig))
        n_pass = sum(ok for _, ok, _ in paired)
        any_pass |= n_pass == len(paired)
        row = {"arm": arm, "pass_count": n_pass, "pass_all": n_pass == len(paired),
               "mitigation_pass_count": sum(ok for _, ok, _ in mitig)}
        for i, (label, ok, val) in enumerate(paired, 1):
            row[f"c{i}_pass"] = ok; row[f"c{i}_value"] = val; row[f"c{i}_label"] = label
        for k in ("usr_ambig", "rho", "silence_loss_pct", "acc_on_anti", "renorm_override", "committed",
                  "ambig_valid_pct", "fail_pct"):
            row[k] = rec.get(k)
        rows.append(row)
    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"\n[interventions] {int(out.pass_all.sum()) if len(out) else 0} of {len(out)} arms pass all six -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
