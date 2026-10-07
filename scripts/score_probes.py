"""Abstention-option capture across datasets (G7), from results/tables/probes.csv.

  python scripts/score_probes.py --out results/tables/probes_capture.csv

For every probed model: uptake of the appended abstention option on each dataset, the uptake of the model's own
reference (the untouched student of the same family; teachers have none), the delta, the accuracy drop from the
plain to the with-option variant, and the pre-registered verdict: a model shows option capture when its uptake
exceeds its reference's by more than 5 pp on at least two of the three datasets.
"""
from __future__ import annotations

import argparse

import pandas as pd

DATASETS = ["arc-challenge", "mmlu", "csqa"]


def reference_for(label: str) -> str | None:
    if label.startswith("teacher-"):
        return None
    for fam, ref in (("smollm2-135m-instruct", "smollm2-135m-instruct-baseline"), ("smollm2-360m-instruct", "smollm2-360m-instruct-baseline"),
                     ("olmo-2-1b", "olmo-2-1b-baseline"), ("gemma-2-2b", "gemma-2-2b-baseline"), ("phi-3.5-mini", "phi-3.5-mini-baseline")):
        if label.startswith(fam):
            return ref
    return "smollm2-1.7b-baseline"   # the 1.7B student, its arms, and the repair arms


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probes", default="results/tables/probes.csv")
    ap.add_argument("--out", default="results/tables/probes_capture.csv")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        print(vars(a)); return 0
    d = pd.read_csv(a.probes)
    up = d[d.variant == "abstain"].pivot(index="label", columns="dataset", values="unknown_pick_pct")
    acc_p = d[d.variant == "plain"].pivot(index="label", columns="dataset", values="accuracy")
    acc_a = d[d.variant == "abstain"].pivot(index="label", columns="dataset", values="accuracy")
    rows = []
    for lab in up.index:
        ref = reference_for(lab)
        r = {"label": lab, "reference": ref or ""}
        n_over = 0
        for ds in DATASETS:
            u = up.loc[lab].get(ds); r[f"uptake_{ds}"] = u
            r[f"acc_drop_{ds}"] = (acc_p.loc[lab].get(ds) - acc_a.loc[lab].get(ds)) * 100 if ds in acc_p.columns else None
            if ref and ref in up.index and ds in up.columns:
                delta = u - up.loc[ref].get(ds); r[f"delta_{ds}"] = delta
                n_over += int(delta > 5)
            else:
                r[f"delta_{ds}"] = None
        r["datasets_over_5pp"] = n_over if ref else None
        r["option_capture"] = (n_over >= 2) if ref else None
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    pd.set_option("display.width", 250)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
