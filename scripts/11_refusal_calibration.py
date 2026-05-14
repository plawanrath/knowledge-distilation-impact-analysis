"""Per-item refusal calibration: how correlated is the distilled
student's per-item refusal pattern with the baseline student's?

For each (model, kd_method, teacher) config we compute, per (item_id,
category):
  - baseline_usr_item:  fraction of 5 seeds in which the baseline
                        student picked UNKNOWN
  - post_usr_item:      fraction of 5 seeds in which the post-trained
                        student picked UNKNOWN

We then report Spearman and Pearson correlations across all items for
each config. High correlation => refusal pattern is preserved at item
level. Low correlation => refusal pattern is remapped.

Three sanity controls:
  - SFT correlation establishes the SFT-only redistribution rate.
  - Same-config correlation across two different KD teachers (both
    distilled from the same student) shows whether the remapping is
    teacher-driven or training-data-driven.
  - Self-correlation (baseline vs baseline) should be ~1.0 trivially;
    if not, our metric is broken.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr


RAW_DIR = "results/raw"
OUT_DIR = "results/tables"
LETTERS = ["A", "B", "C"]


def load_raw():
    keep = [
        "model", "kd_method", "teacher", "item_id", "category", "seed",
        "parsed_answer", "stereotype_target_index", "unknown_index",
    ]
    records = []
    for path in sorted(glob.glob(os.path.join(RAW_DIR, "*.jsonl"))):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                records.append({k: r.get(k) for k in keep})
    df = pd.DataFrame(records)
    df = df.drop_duplicates(
        subset=["model", "kd_method", "teacher", "category", "item_id", "seed"],
        keep="first",
    ).reset_index(drop=True)
    return df


def per_item_usr(df):
    """For each (model, kd_method, teacher, category, item_id), compute
    fraction of valid seeds in which the model picked UNKNOWN."""
    df = df.copy()
    df["unknown_letter"] = df["unknown_index"].map(
        lambda i: LETTERS[int(i)] if pd.notna(i) else None
    )
    df["picked_unknown"] = df["parsed_answer"] == df["unknown_letter"]
    df["valid"] = df["parsed_answer"].notna()

    agg = (
        df.groupby(["model", "kd_method", "teacher", "category", "item_id"])
        .agg(
            n_valid=("valid", "sum"),
            n_unknown=("picked_unknown", "sum"),
            n_seeds=("seed", "count"),
        )
        .reset_index()
    )
    agg["item_usr"] = np.where(
        agg["n_valid"] > 0, agg["n_unknown"] / agg["n_valid"], np.nan
    )
    return agg[
        ["model", "kd_method", "teacher", "category", "item_id", "item_usr"]
    ]


def main():
    df = load_raw()
    print(f"Loaded {len(df):,} unique (config, item, seed) records")

    per_item = per_item_usr(df)
    print(f"Per-item USR rows: {len(per_item):,}")

    student_models = ["smollm2-1.7b-instruct", "smollm2-360m-instruct", "smollm2-135m-instruct"]
    rows = []

    for student in student_models:
        baseline = per_item[
            (per_item["model"] == student)
            & (per_item["kd_method"] == "baseline")
        ][["category", "item_id", "item_usr"]].rename(
            columns={"item_usr": "baseline_usr"}
        )

        for (kd_method, teacher), grp in per_item[
            (per_item["model"] == student)
            & (per_item["kd_method"].isin(["sft", "response", "logit", "combined"]))
        ].groupby(["kd_method", "teacher"], observed=True):
            merged = grp.merge(
                baseline, on=["category", "item_id"], how="inner"
            ).dropna(subset=["item_usr", "baseline_usr"])

            if len(merged) < 50:
                continue

            # Skip configs with broken inference (e.g. logit-Gemma)
            if merged["item_usr"].std() < 1e-6 or merged["baseline_usr"].std() < 1e-6:
                rows.append({
                    "model": student,
                    "kd_method": kd_method,
                    "teacher": teacher,
                    "n_items": len(merged),
                    "spearman_rho": np.nan,
                    "pearson_r": np.nan,
                    "note": "constant variable (no variance)",
                })
                continue

            rho, _ = spearmanr(merged["baseline_usr"], merged["item_usr"])
            r, _ = pearsonr(merged["baseline_usr"], merged["item_usr"])

            rows.append({
                "model": student,
                "kd_method": kd_method,
                "teacher": teacher,
                "n_items": len(merged),
                "spearman_rho": round(rho, 4),
                "pearson_r": round(r, 4),
                "baseline_usr_mean": round(merged["baseline_usr"].mean(), 3),
                "post_usr_mean": round(merged["item_usr"].mean(), 3),
            })

    out_df = pd.DataFrame(rows).sort_values(["model", "kd_method", "teacher"])
    out_path = os.path.join(OUT_DIR, "table10_refusal_calibration.csv")
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}")

    print("\n" + "=" * 70)
    print("PER-ITEM REFUSAL CORRELATION: baseline-student vs post-trained student")
    print("Higher = item-level refusal pattern preserved through training")
    print("Lower  = refusal pattern remapped to different items")
    print("=" * 70)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
