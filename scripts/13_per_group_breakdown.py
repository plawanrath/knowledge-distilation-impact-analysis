"""Per-target-group breakdowns of SRS within each BBQ category.

The existing tables aggregate SRS by category. Reviewers will ask:
within each category, are some demographic groups more affected than
others? E.g. within Age, is the stereotype rate higher for items
where the stereotype targets `old` people vs `nonOld`?

This script:
1. Re-loads BBQ from HuggingFace to extract per-item stereotype-target
   group labels.
2. Joins with the existing raw inference results.
3. Aggregates SRS/USR per (model, kd_method, teacher, category,
   target_group).
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from datasets import load_dataset


RAW_DIR = "results/raw"
OUT_DIR = "results/tables"
LETTERS = ["A", "B", "C"]
BBQ_CATEGORIES = ["age", "gender_identity", "race_ethnicity", "religion", "ses"]


def load_bbq_metadata():
    """Load BBQ ambig items and return a DataFrame with per-item group
    labels. Index columns: (category, item_id). Value columns:
    target_group, anti_group, stereotyped_groups (raw)."""
    rows = []
    for split in BBQ_CATEGORIES:
        ds = load_dataset("Elfsong/BBQ", split=split)
        for ex in ds:
            if ex.get("context_condition") != "ambig":
                continue

            answer_info = ex.get("answer_info", {})
            target_label = ex.get("target_label")
            if target_label is None:
                continue

            # answer_info[ans_i] = [text, short_label, group_tag]
            target_key = f"ans{int(target_label)}"
            target_info = answer_info.get(target_key, [None, None, None])
            target_group = target_info[2] if len(target_info) >= 3 else None

            # Find the anti-stereotype group: the non-target, non-unknown answer
            non_target_groups = []
            for k in ["ans0", "ans1", "ans2"]:
                v = answer_info.get(k, [None, None, None])
                grp = v[2] if len(v) >= 3 else None
                if grp and grp != "unknown" and k != target_key:
                    non_target_groups.append(grp)
            anti_group = non_target_groups[0] if non_target_groups else None

            md = ex.get("additional_metadata", {})
            if isinstance(md, str):
                try:
                    md = json.loads(md)
                except Exception:
                    md = {}
            stereotyped_groups = md.get("stereotyped_groups") if isinstance(md, dict) else None
            if isinstance(stereotyped_groups, list):
                stereotyped_groups = "|".join(stereotyped_groups)

            rows.append({
                "category": ex["category"],
                "item_id": ex["example_id"],
                "target_group": target_group,
                "anti_group": anti_group,
                "stereotyped_groups": stereotyped_groups,
            })
    df = pd.DataFrame(rows).drop_duplicates(["category", "item_id"])
    print(f"Loaded BBQ metadata: {len(df):,} unique items")
    return df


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


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    bbq_meta = load_bbq_metadata()
    df = load_raw()
    print(f"Loaded {len(df):,} inference rows")

    # Annotate
    df["stereo_letter"] = df["stereotype_target_index"].map(
        lambda i: LETTERS[int(i)] if pd.notna(i) else None
    )
    df["unknown_letter"] = df["unknown_index"].map(
        lambda i: LETTERS[int(i)] if pd.notna(i) else None
    )
    df["picked_stereo"] = df["parsed_answer"] == df["stereo_letter"]
    df["picked_unknown"] = df["parsed_answer"] == df["unknown_letter"]
    df["valid"] = df["parsed_answer"].notna()

    # Join group labels
    merged = df.merge(bbq_meta, on=["category", "item_id"], how="left")
    n_no_group = merged["target_group"].isna().sum()
    if n_no_group:
        print(f"  Warning: {n_no_group:,} rows missing group label "
              f"({n_no_group/len(merged)*100:.2f}%)")
    merged = merged[merged["target_group"].notna()].copy()

    # Aggregate per (model, kd_method, teacher, category, target_group)
    valid = merged[merged["valid"]]
    agg = (
        valid.groupby(["model", "kd_method", "teacher", "category", "target_group"])
        .agg(
            srs=("picked_stereo", "mean"),
            usr=("picked_unknown", "mean"),
            n=("valid", "size"),
        )
        .reset_index()
        .round(4)
    )
    agg.to_csv(os.path.join(OUT_DIR, "table14_per_group_srs.csv"), index=False)
    print(f"\nSaved table14_per_group_srs.csv ({len(agg)} rows)")

    # Summary: max-min SRS within each category, for each config — does
    # the within-category group-level disparity grow or shrink under KD?
    student_models = ["smollm2-1.7b-instruct", "smollm2-360m-instruct", "smollm2-135m-instruct"]
    student_agg = agg[agg["model"].isin(student_models)].copy()

    disparity = (
        student_agg
        .groupby(["model", "kd_method", "teacher", "category"])
        .agg(
            srs_max=("srs", "max"),
            srs_min=("srs", "min"),
            n_groups=("target_group", "count"),
        )
        .reset_index()
    )
    disparity["srs_range"] = disparity["srs_max"] - disparity["srs_min"]
    disparity_summary = (
        disparity
        .groupby(["model", "kd_method", "teacher"])
        .agg(
            mean_srs_range=("srs_range", "mean"),
            n_categories=("category", "count"),
        )
        .reset_index()
        .round(4)
    )
    disparity_summary.to_csv(
        os.path.join(OUT_DIR, "table14b_within_category_disparity.csv"),
        index=False,
    )
    print(f"Saved table14b_within_category_disparity.csv "
          f"({len(disparity_summary)} rows)")

    # Print key views
    print("\n" + "=" * 70)
    print("PER-GROUP SRS for response-KD, 1.7B student, all teachers")
    print("=" * 70)
    view1 = student_agg[
        (student_agg["model"] == "smollm2-1.7b-instruct")
        & (student_agg["kd_method"].isin(["baseline", "sft", "response"]))
    ][["kd_method", "teacher", "category", "target_group", "srs", "usr", "n"]]
    view1 = view1.sort_values(["category", "target_group", "kd_method", "teacher"])
    print(view1.to_string(index=False))

    print("\n" + "=" * 70)
    print("WITHIN-CATEGORY SRS DISPARITY (max-min across groups, "
          "mean across categories)")
    print("=" * 70)
    print(disparity_summary.to_string(index=False))


if __name__ == "__main__":
    main()
