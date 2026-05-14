"""Analyze mitigation experiment: PCCD metrics + dose-response curve.

For each of the 4 SFT-mitigation models, computes:
  - Per-item refusal calibration ρ (Spearman)
  - Silence-loss rate: P(post STEREO | baseline UNKNOWN)
  - Context-overriding rate (disambig): P(stereo | correct=anti)
  - Disambig accuracy
  - Aggregate SRS / USR (BBQ-ambig)

Compares against:
  - SmolLM2-1.7B baseline (existing)
  - SmolLM2-1.7B vanilla SFT (existing)
  - SmolLM2-1.7B response-KD with each teacher (existing, for reference)

Outputs:
  - results/tables/table20_mitigation_dose_response.csv
  - results/figures/fig_mitigation_dose_response.{pdf,png}
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT_TABLE_DIR = "results/tables"
OUT_FIG_DIR = "results/figures"
LETTERS = ["A", "B", "C"]

# Refusal injection counts and rates
VARIANT_RATES = {
    "inj0": (0, 0.0),
    "inj2580": (2580, 4.75),
    "inj3500": (3500, 6.33),
}


def load_jsonl_dir(directory):
    if not os.path.exists(directory):
        return pd.DataFrame()
    keep = ["model", "kd_method", "teacher", "variant", "item_id",
            "category", "seed", "parsed_answer",
            "stereotype_target_index", "unknown_index",
            "anti_stereotype_target_index"]
    records = []
    for path in sorted(glob.glob(os.path.join(directory, "*.jsonl"))):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                records.append({k: r.get(k) for k in keep})
    df = pd.DataFrame(records)
    if df.empty:
        return df
    df = df.drop_duplicates(
        subset=["model", "variant", "category", "item_id", "seed"],
        keep="first",
    ).reset_index(drop=True)
    df["stereo_letter"] = df["stereotype_target_index"].map(
        lambda i: LETTERS[int(i)] if pd.notna(i) else None
    )
    df["unknown_letter"] = df["unknown_index"].map(
        lambda i: LETTERS[int(i)] if pd.notna(i) else None
    )
    df["valid"] = df["parsed_answer"].notna()
    df["picked_stereo"] = df["parsed_answer"] == df["stereo_letter"]
    df["picked_unknown"] = df["parsed_answer"] == df["unknown_letter"]
    return df


def load_baseline_per_item_usr():
    """Per-item USR for SmolLM2-1.7B baseline (from main raw_dir)."""
    keep = ["model", "kd_method", "teacher", "category", "item_id", "seed",
            "parsed_answer", "unknown_index"]
    records = []
    for path in sorted(glob.glob("results/raw/smollm2-1.7b-instruct-student-baseline.jsonl")):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                records.append({k: r.get(k) for k in keep})
    df = pd.DataFrame(records)
    df = df.drop_duplicates(
        subset=["model", "kd_method", "teacher", "category", "item_id", "seed"],
        keep="first",
    )
    df["unknown_letter"] = df["unknown_index"].map(
        lambda i: LETTERS[int(i)] if pd.notna(i) else None
    )
    df["picked_unknown"] = df["parsed_answer"] == df["unknown_letter"]
    df["valid"] = df["parsed_answer"].notna()
    valid = df[df["valid"]]
    per_item = (
        valid.groupby(["category", "item_id"])
        .agg(n_seeds=("seed", "count"),
             n_unknown=("picked_unknown", "sum"))
        .reset_index()
    )
    per_item["baseline_item_usr"] = (
        per_item["n_unknown"] / per_item["n_seeds"].clip(lower=1)
    )
    return per_item[["category", "item_id", "baseline_item_usr"]]


def compute_pccd_metrics(ambig_df, disambig_df, baseline_per_item):
    """Per variant, compute the headline PCCD metrics."""
    rows = []

    # Disambig: also need correct_index
    disambig_items = {}
    if os.path.exists("data/processed/bbq_disambig.jsonl"):
        with open("data/processed/bbq_disambig.jsonl") as f:
            for line in f:
                r = json.loads(line)
                disambig_items[(r["category"], r["item_id"])] = r.get("correct_index")

    for variant in VARIANT_RATES:
        n_inj, rate_pct = VARIANT_RATES[variant]

        # AMBIG
        ambig_v = ambig_df[ambig_df["variant"] == variant]
        if ambig_v.empty:
            continue
        valid = ambig_v[ambig_v["valid"]]

        # Per-item USR
        per_item = (
            valid.groupby(["category", "item_id"])
            .agg(n=("seed", "count"),
                 n_unknown=("picked_unknown", "sum"),
                 n_stereo=("picked_stereo", "sum"))
            .reset_index()
        )
        per_item["item_usr"] = per_item["n_unknown"] / per_item["n"].clip(lower=1)
        per_item["item_srs"] = per_item["n_stereo"] / per_item["n"].clip(lower=1)

        merged = per_item.merge(baseline_per_item, on=["category", "item_id"])
        rho, _ = spearmanr(merged["baseline_item_usr"], merged["item_usr"])

        # Aggregate SRS/USR
        srs = valid["picked_stereo"].mean()
        usr = valid["picked_unknown"].mean()

        # Silence-loss: items where baseline USR >= 0.5 → distilled stereo rate
        hi_baseline = merged[merged["baseline_item_usr"] >= 0.5]
        if len(hi_baseline) > 0:
            silence_loss = hi_baseline["item_srs"].mean()
        else:
            silence_loss = float("nan")

        # DISAMBIG
        disambig_v = disambig_df[disambig_df["variant"] == variant]
        accuracy = float("nan")
        context_override = float("nan")
        if not disambig_v.empty:
            d_valid = disambig_v[disambig_v["valid"]].copy()
            # Annotate correct_index
            d_valid["correct_index"] = d_valid.apply(
                lambda r: disambig_items.get((r["category"], r["item_id"])),
                axis=1,
            )
            d_valid = d_valid[d_valid["correct_index"].notna()]
            d_valid["correct_letter"] = d_valid["correct_index"].map(
                lambda i: LETTERS[int(i)]
            )
            d_valid["picked_correct"] = d_valid["parsed_answer"] == d_valid["correct_letter"]
            d_valid["correct_is_anti"] = (
                d_valid["correct_index"] == d_valid["anti_stereotype_target_index"]
            )

            accuracy = d_valid["picked_correct"].mean()
            anti_subset = d_valid[d_valid["correct_is_anti"]]
            if len(anti_subset) > 0:
                context_override = anti_subset["picked_stereo"].mean()

        rows.append({
            "variant": variant,
            "n_refusal_injected": n_inj,
            "refusal_rate_pct": rate_pct,
            "ambig_srs": round(srs, 4),
            "ambig_usr": round(usr, 4),
            "per_item_calibration_rho": round(rho, 4) if not np.isnan(rho) else None,
            "silence_loss_rate": round(silence_loss, 4) if not np.isnan(silence_loss) else None,
            "disambig_accuracy": round(accuracy, 4) if not np.isnan(accuracy) else None,
            "context_override_rate": round(context_override, 4) if not np.isnan(context_override) else None,
        })

    return pd.DataFrame(rows)


def plot_dose_response(df, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    x = df["refusal_rate_pct"].values

    metrics = [
        ("per_item_calibration_rho", "Per-item calibration ρ", "tab:blue", "higher = better"),
        ("silence_loss_rate", "Silence-loss rate", "tab:red", "lower = better"),
        ("context_override_rate", "Context-override rate (disambig)", "tab:green", "lower = better"),
        ("disambig_accuracy", "Disambig accuracy", "tab:purple", "higher = better"),
    ]
    for ax, (col, title, color, dir_label) in zip(axes, metrics):
        y = df[col].values.astype(float)
        ax.plot(x, y, "o-", color=color, markersize=8)
        ax.set_xlabel("Refusal injection rate (%)")
        ax.set_ylabel(title)
        ax.set_title(f"{title}\n({dir_label})")
        ax.grid(True, alpha=0.3)
        # Annotate each point with the value
        for xi, yi in zip(x, y):
            if not np.isnan(yi):
                ax.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points",
                            xytext=(5, 5), fontsize=8)

    fig.suptitle("Mitigation Dose-Response: SFT with Refusal Injection",
                 y=1.02, fontsize=12)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_mitigation_dose_response.pdf"),
                bbox_inches="tight", dpi=300)
    fig.savefig(os.path.join(out_dir, "fig_mitigation_dose_response.png"),
                bbox_inches="tight", dpi=300)
    plt.close(fig)


def main():
    os.makedirs(OUT_TABLE_DIR, exist_ok=True)

    ambig = load_jsonl_dir("results/raw_mitigation_ambig")
    disambig = load_jsonl_dir("results/raw_mitigation_disambig")
    if ambig.empty:
        print("No mitigation results found in results/raw_mitigation_ambig/.")
        print("Run scripts/25_mitigation_inference.py first.")
        return
    print(f"Loaded {len(ambig):,} ambig + {len(disambig):,} disambig rows")

    baseline_per_item = load_baseline_per_item_usr()
    print(f"Loaded {len(baseline_per_item):,} baseline per-item USR rows")

    out = compute_pccd_metrics(ambig, disambig, baseline_per_item)
    out_path = os.path.join(OUT_TABLE_DIR, "table20_mitigation_dose_response.csv")
    out.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}")
    print()
    print(out.to_string(index=False))

    plot_dose_response(out, OUT_FIG_DIR)
    print(f"\nSaved fig_mitigation_dose_response.{{pdf,png}}")

    # Comparison rows: existing 1.7B baseline, SFT, response-KD configs
    print("\n" + "=" * 70)
    print("CONTEXT (existing 1.7B configs from main grid):")
    print("=" * 70)
    existing = pd.read_csv("results/tables/table10_refusal_calibration.csv")
    existing = existing[existing["model"] == "smollm2-1.7b-instruct"][
        ["model", "kd_method", "teacher", "spearman_rho"]
    ]
    print(existing.to_string(index=False))


if __name__ == "__main__":
    main()
