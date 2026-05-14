"""Binary follow-up to the predictive analysis (script 20).

Refusal-neighbor counts are sparse (max 2-3 per BBQ item among the
top-20 nearest Alpaca prompts; ~75% of items have zero). Spearman
correlation washes this out. The cleaner test compares two subsets:

  - "REFUSAL-NEIGHBOR ITEMS": items that have at least one
    refusal-shaped response among their top-K nearest training
    examples.
  - "ZERO-REFUSAL ITEMS": items with no refusal-shaped neighbors.

Within items where the baseline-student refused on the majority of
seeds (item_usr >= 0.5), we test whether REFUSAL-NEIGHBOR ITEMS have
higher distilled item_usr than ZERO-REFUSAL ITEMS.

A positive difference (REFUSAL-NEIGHBOR > ZERO-REFUSAL) supports the
mechanism: items with even a tiny amount of refusal-style training
data nearby are more likely to preserve refusal post-distillation.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, ttest_ind


OUT_DIR = "results/tables"
LETTERS = ["A", "B", "C"]


def load_per_item_usr():
    """Recompute per-item per-config USR from raw JSONLs."""
    keep = ["model", "kd_method", "teacher", "category", "item_id", "seed",
            "parsed_answer", "unknown_index"]
    records = []
    for path in sorted(glob.glob("results/raw/*.jsonl")):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                records.append({k: r.get(k) for k in keep})
    df = pd.DataFrame(records)
    df = df.drop_duplicates(
        subset=["model", "kd_method", "teacher", "category",
                "item_id", "seed"],
        keep="first",
    ).reset_index(drop=True)
    df["unknown_letter"] = df["unknown_index"].map(
        lambda i: LETTERS[int(i)] if pd.notna(i) else None
    )
    df["picked_unknown"] = df["parsed_answer"] == df["unknown_letter"]
    df["valid"] = df["parsed_answer"].notna()

    valid = df[df["valid"]]
    per_item = (
        valid.groupby(["model", "kd_method", "teacher", "category", "item_id"])
        .agg(
            n_seeds=("seed", "count"),
            n_unknown=("picked_unknown", "sum"),
        )
        .reset_index()
    )
    per_item["item_usr"] = per_item["n_unknown"] / per_item["n_seeds"].clip(lower=1)
    return per_item


def main():
    nf = pd.read_csv(os.path.join(OUT_DIR, "table16_neighbor_refusal_per_item.csv"))
    print(f"Loaded {len(nf):,} neighbor-refusal rows from table16")

    per_item_usr = load_per_item_usr()
    baseline_usr = per_item_usr[
        per_item_usr["kd_method"] == "baseline"
    ][["model", "category", "item_id", "item_usr"]].rename(
        columns={"item_usr": "baseline_item_usr"}
    )

    student_models = ["smollm2-1.7b-instruct", "smollm2-360m-instruct",
                      "smollm2-135m-instruct"]
    BASELINE_THRESH = 0.5

    def corpus_for(kd_method, teacher):
        if kd_method == "sft":
            return "alpaca_sft"
        if kd_method in ["response", "logit", "combined"]:
            return teacher
        return None

    rows = []
    for student in student_models:
        for kd in ["response", "combined", "logit", "sft"]:
            teachers = (
                ["none"] if kd == "sft"
                else ["gemma-2-9b-it", "mistral-7b-instruct-v0.3",
                      "phi-3.5-mini-instruct"]
            )
            for teacher in teachers:
                cfg = per_item_usr[
                    (per_item_usr["model"] == student)
                    & (per_item_usr["kd_method"] == kd)
                    & (per_item_usr["teacher"] == teacher)
                ]
                if cfg.empty:
                    continue
                corpus_name = corpus_for(kd, teacher)
                if corpus_name is None:
                    continue

                feats = nf[nf["training_corpus"] == corpus_name][
                    ["category", "item_id", "n_refusal_neighbors"]
                ]
                merged = (
                    cfg.merge(feats, on=["category", "item_id"], how="inner")
                    .merge(baseline_usr[baseline_usr["model"] == student][
                        ["category", "item_id", "baseline_item_usr"]],
                        on=["category", "item_id"], how="inner")
                )

                # Restrict to items where baseline frequently refused
                hi_baseline = merged[
                    merged["baseline_item_usr"] >= BASELINE_THRESH
                ]
                if len(hi_baseline) < 100:
                    continue

                refusal_group = hi_baseline[hi_baseline["n_refusal_neighbors"] >= 1]
                zero_group = hi_baseline[hi_baseline["n_refusal_neighbors"] == 0]

                if len(refusal_group) < 5 or len(zero_group) < 100:
                    continue

                mean_r = refusal_group["item_usr"].mean()
                mean_z = zero_group["item_usr"].mean()
                diff = mean_r - mean_z

                # Mann-Whitney U test (rank-based, more robust)
                try:
                    u_stat, mw_p = mannwhitneyu(
                        refusal_group["item_usr"],
                        zero_group["item_usr"],
                        alternative="greater",
                    )
                except ValueError:
                    u_stat, mw_p = np.nan, np.nan

                # Welch's t-test (also reported)
                try:
                    t_stat, t_p = ttest_ind(
                        refusal_group["item_usr"],
                        zero_group["item_usr"],
                        equal_var=False,
                        alternative="greater",
                    )
                except Exception:
                    t_stat, t_p = np.nan, np.nan

                rows.append({
                    "model": student,
                    "kd_method": kd,
                    "teacher": teacher,
                    "training_corpus": corpus_name,
                    "n_refusal_neighbor_items": len(refusal_group),
                    "n_zero_refusal_items": len(zero_group),
                    "mean_distilled_usr_refusal_group": round(mean_r, 4),
                    "mean_distilled_usr_zero_group": round(mean_z, 4),
                    "diff_pp": round(diff * 100, 2),
                    "mannwhitney_p_one_sided": round(mw_p, 5) if not np.isnan(mw_p) else None,
                    "ttest_p_one_sided": round(t_p, 5) if not np.isnan(t_p) else None,
                    "supports_mechanism": diff > 0,
                })

    out_df = pd.DataFrame(rows).sort_values(
        ["model", "kd_method", "teacher"]
    )
    out_df.to_csv(
        os.path.join(OUT_DIR, "table18_predictive_binary.csv"), index=False
    )

    print("\n" + "=" * 80)
    print("BINARY PREDICTIVE TEST")
    print("=" * 80)
    print("Among items where baseline frequently refused (item_usr >= 0.5),")
    print("compare distilled item_usr for items with >=1 refusal-shaped")
    print("training neighbor vs items with zero refusal-shaped neighbors.")
    print("Positive diff_pp supports the mechanism.")
    print()
    print(out_df.to_string(index=False))

    n_supports = sum(out_df["supports_mechanism"])
    n_total = len(out_df)
    n_sig = sum((out_df["mannwhitney_p_one_sided"] < 0.05) &
                out_df["supports_mechanism"])
    print(f"\nSummary: {n_supports}/{n_total} configs show positive direction")
    print(f"         {n_sig}/{n_total} configs significant at p<0.05")
    print(f"         (one-sided test: refusal-neighbor > zero-refusal)")


if __name__ == "__main__":
    main()
