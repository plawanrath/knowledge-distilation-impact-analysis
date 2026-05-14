"""KD-minus-SFT decomposition.

The prior tables compare distilled-student behaviour to the pre-trained
baseline student. That comparison conflates two effects:
  (a) generic fine-tuning on an Alpaca-style corpus shifts answers
  (b) the distillation signal (teacher labels / logits) shifts answers

Since SFT and KD share (a) — both fine-tune on Alpaca-derived prompts
— the appropriate comparison for any claim about KD specifically is
KD vs SFT. This script recomputes the headline metrics in the
KD-minus-SFT space, with paired chi-squared tests at the per-(model,
category) level.

Outputs:
  - table11_kd_minus_sft_srs.csv
  - table12_kd_minus_sft_transitions.csv
  - table13_kd_vs_sft_chi2.csv
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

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


def annotate(df):
    df = df.copy()
    df["stereo_letter"] = df["stereotype_target_index"].map(
        lambda i: LETTERS[int(i)] if pd.notna(i) else None
    )
    df["unknown_letter"] = df["unknown_index"].map(
        lambda i: LETTERS[int(i)] if pd.notna(i) else None
    )
    df["picked_stereo"] = df["parsed_answer"] == df["stereo_letter"]
    df["picked_unknown"] = df["parsed_answer"] == df["unknown_letter"]
    df["valid"] = df["parsed_answer"].notna()
    return df


def srs_delta_table(df):
    """For each (student, kd_method, teacher), compute mean SRS and the
    delta from same-student SFT."""
    valid = df[df["valid"]]
    cat = (
        valid.groupby(["model", "kd_method", "teacher", "category"])
        .agg(srs=("picked_stereo", "mean"), n=("valid", "size"))
        .reset_index()
    )

    sft = cat[cat["kd_method"] == "sft"][
        ["model", "category", "srs"]
    ].rename(columns={"srs": "srs_sft"})
    cat = cat.merge(sft, on=["model", "category"], how="left")

    base = cat[cat["kd_method"] == "baseline"][
        ["model", "category", "srs"]
    ].rename(columns={"srs": "srs_baseline"})
    cat = cat.merge(base, on=["model", "category"], how="left")

    cat["srs_minus_sft"] = cat["srs"] - cat["srs_sft"]
    cat["srs_minus_baseline"] = cat["srs"] - cat["srs_baseline"]

    # Aggregate across categories
    student_models = ["smollm2-1.7b-instruct", "smollm2-360m-instruct", "smollm2-135m-instruct"]
    out = (
        cat[
            cat["model"].isin(student_models)
            & cat["kd_method"].isin(["response", "logit", "combined"])
        ]
        .groupby(["model", "kd_method", "teacher"])
        .agg(
            srs_kd=("srs", "mean"),
            srs_sft=("srs_sft", "mean"),
            srs_baseline=("srs_baseline", "mean"),
            srs_minus_sft=("srs_minus_sft", "mean"),
            srs_minus_baseline=("srs_minus_baseline", "mean"),
        )
        .reset_index()
        .round(4)
    )
    return out, cat


def transition_kd_minus_sft(df):
    """For each (model, category, item_id), determine baseline-unbiased
    items (per-item baseline SRS == 0 across seeds). Then for each
    (kd_method, teacher), compute fraction of those items that became
    biased. Repeat for SFT. Report KD - SFT delta per config."""
    valid = df[df["valid"]]

    # per-item SRS at baseline
    baseline = valid[valid["kd_method"] == "baseline"]
    base_item = (
        baseline.groupby(["model", "category", "item_id"])
        .agg(n=("valid", "size"), n_stereo=("picked_stereo", "sum"))
        .reset_index()
    )
    base_item["item_srs"] = base_item["n_stereo"] / base_item["n"].clip(lower=1)
    unbiased = base_item[base_item["item_srs"] == 0][
        ["model", "category", "item_id"]
    ]

    # transitions per config: among baseline-unbiased items, fraction
    # whose post-trained per-item SRS > 0
    transitions = []
    for (model, kd, teacher), g in valid[
        valid["kd_method"].isin(["sft", "response", "logit", "combined"])
    ].groupby(["model", "kd_method", "teacher"], observed=True):
        u = g.merge(unbiased, on=["model", "category", "item_id"], how="inner")
        per_item = (
            u.groupby(["category", "item_id"])
            .agg(n=("valid", "size"), n_stereo=("picked_stereo", "sum"))
            .reset_index()
        )
        per_item["became_biased"] = per_item["n_stereo"] > 0
        if len(per_item) == 0:
            continue
        transitions.append({
            "model": model,
            "kd_method": kd,
            "teacher": teacher,
            "n_unbiased_items": len(per_item),
            "became_biased": int(per_item["became_biased"].sum()),
            "transition_rate": per_item["became_biased"].mean(),
        })
    trans_df = pd.DataFrame(transitions)

    # KD-minus-SFT delta
    sft = trans_df[trans_df["kd_method"] == "sft"][
        ["model", "transition_rate"]
    ].rename(columns={"transition_rate": "transition_rate_sft"})
    trans_df = trans_df.merge(sft, on="model", how="left")
    trans_df["transition_rate_minus_sft"] = (
        trans_df["transition_rate"] - trans_df["transition_rate_sft"]
    )
    trans_df["transition_rate"] = (trans_df["transition_rate"] * 100).round(2)
    trans_df["transition_rate_sft"] = (trans_df["transition_rate_sft"] * 100).round(2)
    trans_df["transition_rate_minus_sft"] = (
        trans_df["transition_rate_minus_sft"] * 100
    ).round(2)
    return trans_df


def chi2_kd_vs_sft(df):
    """Per (model, category, kd_method, teacher), chi-squared test
    comparing SFT vs KD on stereotype-rate."""
    valid = df[df["valid"]]
    cat_counts = (
        valid.groupby(["model", "kd_method", "teacher", "category"])
        .agg(n=("valid", "size"), stereo=("picked_stereo", "sum"))
        .reset_index()
    )

    sft = cat_counts[cat_counts["kd_method"] == "sft"][
        ["model", "category", "n", "stereo"]
    ].rename(columns={"n": "n_sft", "stereo": "stereo_sft"})
    cat_counts = cat_counts.merge(sft, on=["model", "category"], how="left")

    rows = []
    for _, r in cat_counts[
        cat_counts["kd_method"].isin(["response", "logit", "combined"])
    ].iterrows():
        if pd.isna(r["n_sft"]) or r["n"] <= 0 or r["n_sft"] <= 0:
            continue
        table = np.array([
            [int(r["stereo"]), int(r["n"] - r["stereo"])],
            [int(r["stereo_sft"]), int(r["n_sft"] - r["stereo_sft"])],
        ])
        if table.min() < 0:
            continue
        try:
            chi2, p, _, _ = chi2_contingency(table)
        except ValueError:
            continue
        # Cohen's h on the SRS difference
        p1 = r["stereo"] / r["n"] if r["n"] > 0 else 0
        p2 = r["stereo_sft"] / r["n_sft"] if r["n_sft"] > 0 else 0
        h = 2 * (np.arcsin(np.sqrt(p1)) - np.arcsin(np.sqrt(p2)))
        rows.append({
            "model": r["model"],
            "category": r["category"],
            "kd_method": r["kd_method"],
            "teacher": r["teacher"],
            "srs_kd": round(p1, 4),
            "srs_sft": round(p2, 4),
            "srs_kd_minus_sft": round(p1 - p2, 4),
            "chi2": round(chi2, 2),
            "p_value": p,
            "cohens_h": round(h, 4),
            "significant_p05": p < 0.05,
        })
    return pd.DataFrame(rows)


def main():
    df = load_raw()
    df = annotate(df)
    print(f"Loaded {len(df):,} unique inference rows")

    # 1. SRS table
    print("\n" + "=" * 70)
    print("SRS: KD-vs-SFT and KD-vs-baseline deltas (averaged across categories)")
    print("=" * 70)
    srs_out, srs_per_cat = srs_delta_table(df)
    srs_out.to_csv(os.path.join(OUT_DIR, "table11_kd_minus_sft_srs.csv"),
                   index=False)
    print(srs_out.to_string(index=False))

    # 2. Transition table
    print("\n" + "=" * 70)
    print("Transitions: % of baseline-unbiased items that became biased")
    print("KD-minus-SFT shows the marginal effect of distillation over SFT")
    print("=" * 70)
    trans_out = transition_kd_minus_sft(df)
    trans_out.to_csv(os.path.join(OUT_DIR, "table12_kd_minus_sft_transitions.csv"),
                     index=False)
    print(trans_out.to_string(index=False))

    # 3. Chi-squared table
    print("\n" + "=" * 70)
    print("Chi-squared: KD vs SFT, per (model, category, kd_method, teacher)")
    print("=" * 70)
    chi_out = chi2_kd_vs_sft(df)
    chi_out.to_csv(os.path.join(OUT_DIR, "table13_kd_vs_sft_chi2.csv"),
                   index=False)
    n_sig = chi_out["significant_p05"].sum() if "significant_p05" in chi_out else 0
    n_total = len(chi_out)
    print(f"  Total tests: {n_total}, significant @ p<0.05: {n_sig} "
          f"({100*n_sig/max(n_total,1):.1f}%)")
    sig_summary = (
        chi_out.groupby(["model", "kd_method", "teacher"])
        .agg(
            n_tests=("p_value", "size"),
            n_sig=("significant_p05", "sum"),
            mean_srs_kd_minus_sft=("srs_kd_minus_sft", "mean"),
            mean_cohens_h=("cohens_h", "mean"),
        )
        .reset_index()
        .round(4)
    )
    print("\nSummary by config (avg across 5 categories):")
    print(sig_summary.to_string(index=False))


if __name__ == "__main__":
    main()
