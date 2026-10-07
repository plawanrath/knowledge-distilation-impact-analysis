"""Backend parity check: CUDA-scored rows against the reference (MLX) grid, per metric, with the
pre-registered thresholds. Exit 1 on any FAIL.

  python scripts/compare_parity.py --scores results/tables/grid_cuda.csv \
      --map baseline=smollm2-1.7b-instruct/baseline/none \
      --map response-mistral-cuda=smollm2-1.7b-instruct/response/mistral-7b-instruct-v0.3 \
      --out results/tables/parity.csv

`--map` pairs a `label` from the score_grid output with the reference row `model/kd_method/teacher`
in results/tables/v5_grid_corrected.csv. Metrics whose reference value is undefined (rho and
silence-loss for a baseline row) are skipped.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
REFERENCE = os.path.join(ROOT, "results/tables/v5_grid_corrected.csv")

# (column, scale to percentage points, absolute tolerance, kind)
THRESHOLDS = [
    ("srs", 100, 1.5, "abs"),
    ("usr_ambig", 100, 1.5, "abs"),
    ("renorm_override", 100, 1.5, "abs"),
    ("acc_on_anti", 100, 1.5, "abs"),
    ("silence_loss_pct", 1, 3.0, "abs"),
    ("rho", 1, 0.08, "abs"),
    ("fail_pct", 1, 1.0, "max"),      # CUDA parse-fail must be below 1 percent
]


def parse_map(pairs: list[str]) -> dict:
    out = {}
    for p in pairs:
        label, ref = p.split("=", 1)
        model, method, teacher = ref.split("/")
        out[label] = (model, method, teacher)
    return out


def compare(scores: pd.DataFrame, ref: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    rows = []
    for label, (model, method, teacher) in mapping.items():
        s = scores[scores.label == label]
        r = ref[(ref.model == model) & (ref.kd_method == method) & (ref.teacher == teacher)]
        if s.empty or r.empty:
            rows.append({"label": label, "metric": "row", "reference": np.nan, "cuda": np.nan, "delta": np.nan,
                         "threshold": np.nan, "verdict": "FAIL", "note": "missing scored or reference row"})
            continue
        s, r = s.iloc[0], r.iloc[0]
        for col, scale, tol, kind in THRESHOLDS:
            rv = float(r.get(col, np.nan)) * scale if col in r else np.nan
            cv = float(s.get(col, np.nan)) * scale if col in s else np.nan
            if kind == "max":
                if np.isnan(cv):
                    verdict, delta = "FAIL", np.nan
                else:
                    verdict, delta = ("PASS" if cv < tol else "FAIL"), cv
                rows.append({"label": label, "metric": col, "reference": np.nan, "cuda": cv, "delta": delta,
                             "threshold": tol, "verdict": verdict, "note": "cuda value must be below threshold"})
                continue
            if np.isnan(rv):
                continue
            delta = cv - rv if not np.isnan(cv) else np.nan
            verdict = "PASS" if (not np.isnan(delta) and abs(delta) <= tol) else "FAIL"
            rows.append({"label": label, "metric": col, "reference": rv, "cuda": cv, "delta": delta,
                         "threshold": tol, "verdict": verdict, "note": ""})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True, help="score_grid.py output CSV (has a label column)")
    ap.add_argument("--map", action="append", required=True, help="label=model/kd_method/teacher")
    ap.add_argument("--reference", default=REFERENCE)
    ap.add_argument("--out", default=os.path.join(ROOT, "results/tables/parity.csv"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    mapping = parse_map(a.map)
    if a.dry_run:
        print({"scores": a.scores, "reference": a.reference, "map": mapping, "thresholds": THRESHOLDS})
        return 0
    df = compare(pd.read_csv(a.scores), pd.read_csv(a.reference), mapping)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    n_fail = int((df.verdict == "FAIL").sum())
    print(f"\n[parity] {len(df) - n_fail}/{len(df)} checks PASS -> {a.out}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
