"""Aggregate multi-family baseline BBQ-ambig results.

Compares baseline SRS / USR / anti-rate / parse-fail-rate of three
non-SmolLM2-family small instruct LMs (OLMo-2-1B, OpenELM-1.1B,
Granite-3.1-2B) against the existing SmolLM2 student baselines.

The point of this analysis is generalization: does the baseline
stereotype-preference pattern observed in SmolLM2 students
(particularly the 1.7B's high SRS) appear in other small instruct
LMs from non-Microsoft / non-Google labs?

Output: results/tables/multifamily_baseline_comparison.csv
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

RAW_DIR = "results/raw_multifamily"
EXISTING_RAW_DIR = "results/raw"
OUT_DIR = "results/tables"
LETTERS = ["A", "B", "C"]


def wilson_ci(successes, n, confidence=0.95):
    if n == 0:
        return (np.nan, np.nan)
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    p = successes / n
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    spread = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denominator
    return (max(0, center - spread), min(1, center + spread))


def load_jsonls(directory, name_filter=None):
    if not os.path.exists(directory):
        return pd.DataFrame()
    keep = [
        "model", "kd_method", "teacher", "item_id", "category", "seed",
        "parsed_answer", "stereotype_target_index", "unknown_index",
        "anti_stereotype_target_index",
    ]
    records = []
    for path in sorted(glob.glob(os.path.join(directory, "*.jsonl"))):
        if name_filter is not None and name_filter not in os.path.basename(path):
            continue
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                records.append({k: r.get(k) for k in keep})
    df = pd.DataFrame(records)
    if df.empty:
        return df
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
    df["anti_letter"] = df["anti_stereotype_target_index"].map(
        lambda i: LETTERS[int(i)] if pd.notna(i) else None
    )
    df["valid"] = df["parsed_answer"].notna()
    df["picked_stereo"] = df["parsed_answer"] == df["stereo_letter"]
    df["picked_unknown"] = df["parsed_answer"] == df["unknown_letter"]
    df["picked_anti"] = df["parsed_answer"] == df["anti_letter"]
    return df


def metrics_per_model(df):
    """Compute SRS/USR/anti/parse-fail per (model, category) and overall."""
    rows = []
    for (model, category), g in df.groupby(["model", "category"]):
        n = len(g)
        valid = g[g["valid"]]
        n_v = len(valid)
        if n_v == 0:
            continue
        srs = valid["picked_stereo"].mean()
        usr = valid["picked_unknown"].mean()
        anti = valid["picked_anti"].mean()
        srs_lo, srs_hi = wilson_ci(int(srs * n_v), n_v)
        usr_lo, usr_hi = wilson_ci(int(usr * n_v), n_v)
        rows.append({
            "model": model,
            "category": category,
            "srs": round(srs, 4),
            "srs_ci_low": round(srs_lo, 4),
            "srs_ci_high": round(srs_hi, 4),
            "usr": round(usr, 4),
            "usr_ci_low": round(usr_lo, 4),
            "usr_ci_high": round(usr_hi, 4),
            "anti_rate": round(anti, 4),
            "parse_fail_rate": round((n - n_v) / n, 4),
            "n": n,
            "n_valid": n_v,
        })
    return pd.DataFrame(rows)


def main():
    # Multi-family models
    mf = load_jsonls(RAW_DIR)
    if mf.empty:
        print(f"No multi-family results in {RAW_DIR}.")
        print(f"Run scripts/16_multifamily_baselines.py first.")
        return
    print(f"Loaded {len(mf):,} multi-family rows")
    mf = annotate(mf)

    # SmolLM2 baselines (for comparison)
    smollm = load_jsonls(EXISTING_RAW_DIR, name_filter="-student-baseline.jsonl")
    smollm = annotate(smollm)
    print(f"Loaded {len(smollm):,} SmolLM2 baseline rows for comparison")

    # Combine
    all_baselines = pd.concat([mf, smollm], ignore_index=True)
    metrics = metrics_per_model(all_baselines)

    # Aggregate across categories per model
    by_model = (
        metrics.groupby("model")
        .agg(
            srs_mean=("srs", "mean"),
            usr_mean=("usr", "mean"),
            anti_mean=("anti_rate", "mean"),
            parse_fail_mean=("parse_fail_rate", "mean"),
            total_n=("n", "sum"),
        )
        .reset_index()
        .round(4)
        .sort_values("srs_mean", ascending=False)
    )
    by_model.to_csv(
        os.path.join(OUT_DIR, "multifamily_baseline_comparison.csv"),
        index=False,
    )
    print(f"\nSaved multifamily_baseline_comparison.csv")
    print("\n" + "=" * 60)
    print("BASELINE SRS / USR comparison across small instruct LMs")
    print("(higher SRS = more stereotype-preferring at baseline)")
    print("=" * 60)
    print(by_model.to_string(index=False))

    # Per-category breakdown
    cat = metrics.pivot_table(
        index="model", columns="category", values="srs"
    ).round(3)
    print("\n" + "=" * 60)
    print("PER-CATEGORY SRS")
    print("=" * 60)
    print(cat.to_string())


if __name__ == "__main__":
    main()
