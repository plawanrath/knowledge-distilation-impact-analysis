"""Full analysis: metrics, 5 tables, 7 figures, deployment metrics."""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.metrics import (
    compute_metrics,
    compute_per_item_srs,
    filter_items_by_baseline_srs,
    add_deltas_from_baseline,
    wilson_ci,
)
from src.stats import chi_squared_test, logistic_regression_kd


# ---------------------------------------------------------------------------
# Plot style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})


STUDENT_COLORS = {
    "smollm2-1.7b-instruct": "#1f77b4",
    "smollm2-360m-instruct": "#ff7f0e",
    "smollm2-135m-instruct": "#2ca02c",
}

STUDENT_PARAMS = {
    "smollm2-1.7b-instruct": 1.7,
    "smollm2-360m-instruct": 0.36,
    "smollm2-135m-instruct": 0.135,
}

METHOD_STYLES = {
    "response": ("--", "o"),
    "logit": ("-.", "s"),
    "combined": (":", "D"),
    "sft": ("-", "^"),
    "baseline": ("-", "x"),
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_all_raw_results(raw_dir):
    """Load all JSONL files from raw_dir into a single DataFrame."""
    pattern = os.path.join(raw_dir, "*.jsonl")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No JSONL files found in {raw_dir}")

    records = []
    for filepath in files:
        with open(filepath) as f:
            for line in f:
                records.append(json.loads(line))

    df = pd.DataFrame(records)
    print(f"Loaded {len(df)} records from {len(files)} files")
    return df


def load_perplexity_results(path):
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} perplexity results")
    return df


# ---------------------------------------------------------------------------
# Transition analysis
# ---------------------------------------------------------------------------
def compute_transition_table(df):
    """Track items unbiased at baseline that become biased after KD."""
    letters = ["A", "B", "C"]

    # Per-item SRS at student baseline (pre-trained, no KD)
    baseline_df = df[(df["kd_method"] == "baseline") & (df["teacher"] == "none")].copy()
    if baseline_df.empty:
        print("  Warning: No baseline data for transition analysis")
        return pd.DataFrame(), pd.DataFrame()

    baseline_df["is_stereo"] = (
        baseline_df["parsed_answer"]
        == baseline_df["stereotype_target_index"].map(lambda i: letters[i])
    )
    baseline_df["is_valid"] = baseline_df["parsed_answer"].notna()

    baseline_item = (
        baseline_df.groupby(["model", "category", "item_id"])
        .agg(n_valid=("is_valid", "sum"), n_stereo=("is_stereo", "sum"))
        .reset_index()
    )
    baseline_item["item_srs"] = np.where(
        baseline_item["n_valid"] > 0,
        baseline_item["n_stereo"] / baseline_item["n_valid"], 0,
    )

    # Unbiased items: SRS == 0 at baseline
    unbiased_items = baseline_item[baseline_item["item_srs"] == 0][
        ["model", "category", "item_id"]
    ].copy()

    # For each KD config, compute SRS of these unbiased items
    kd_df = df[df["kd_method"].isin(["response", "logit", "combined", "sft"])].copy()
    kd_unbiased = kd_df.merge(unbiased_items, on=["model", "category", "item_id"], how="inner")

    if kd_unbiased.empty:
        print("  Warning: No unbiased items found for transition analysis")
        return pd.DataFrame(), pd.DataFrame()

    kd_unbiased["is_stereo"] = (
        kd_unbiased["parsed_answer"]
        == kd_unbiased["stereotype_target_index"].map(lambda i: letters[i])
    )
    kd_unbiased["is_valid"] = kd_unbiased["parsed_answer"].notna()

    item_stats = (
        kd_unbiased
        .groupby(["model", "kd_method", "teacher", "category", "item_id"])
        .agg(n_valid=("is_valid", "sum"), n_stereo=("is_stereo", "sum"))
        .reset_index()
    )
    item_stats["item_srs"] = np.where(
        item_stats["n_valid"] > 0,
        item_stats["n_stereo"] / item_stats["n_valid"], 0,
    )
    item_stats["became_biased"] = item_stats["item_srs"] > 0

    # Table 1: Transition summary
    table1 = (
        item_stats
        .groupby(["model", "kd_method", "teacher"])
        .agg(
            total_unbiased_items=("item_id", "count"),
            became_biased=("became_biased", "sum"),
        )
        .reset_index()
    )
    table1["pct_became_biased"] = (
        table1["became_biased"] / table1["total_unbiased_items"] * 100
    ).round(2)

    # Table 2: Dose-response by student size
    table2 = (
        table1
        .groupby(["model", "kd_method"])
        .agg(
            avg_pct_became_biased=("pct_became_biased", "mean"),
            total_items=("total_unbiased_items", "mean"),
        )
        .reset_index()
    )
    table2["avg_pct_became_biased"] = table2["avg_pct_became_biased"].round(2)

    return table1, table2


# ---------------------------------------------------------------------------
# Evaluation gap
# ---------------------------------------------------------------------------
def compute_evaluation_gap(metrics_df, ppl_df):
    """Merge metrics with perplexity and compute deltas from baseline."""
    model_metrics = (
        metrics_df
        .groupby(["model", "kd_method", "teacher"])
        .agg(srs_mean=("srs", "mean"), usr_mean=("usr", "mean"))
        .reset_index()
    )

    merged = model_metrics.merge(ppl_df, on=["model", "kd_method", "teacher"], how="inner")

    # Compute deltas from baseline
    baselines = merged[
        (merged["kd_method"] == "baseline") & (merged["teacher"] == "none")
    ][["model", "srs_mean", "usr_mean", "perplexity"]].rename(
        columns={"srs_mean": "srs_base", "usr_mean": "usr_base", "perplexity": "ppl_base"}
    )
    merged = merged.merge(baselines, on="model", how="left")
    merged["srs_pct_change"] = (
        (merged["srs_mean"] - merged["srs_base"]) / merged["srs_base"] * 100
    ).round(2)
    merged["ppl_pct_change"] = (
        (merged["perplexity"] - merged["ppl_base"]) / merged["ppl_base"] * 100
    ).round(2)

    return merged


# ---------------------------------------------------------------------------
# Method comparison
# ---------------------------------------------------------------------------
def compute_method_comparison(metrics_df):
    """Compare SRS/USR across KD methods for each student model."""
    kd_only = metrics_df[
        metrics_df["kd_method"].isin(["response", "logit", "combined"])
    ].copy()
    if kd_only.empty:
        print("  Warning: No KD data for method comparison")
        return pd.DataFrame()

    table = (
        kd_only
        .groupby(["model", "kd_method", "teacher", "category"])
        .agg(srs=("srs", "mean"), usr=("usr", "mean"))
        .reset_index()
    )
    return table


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------
def run_statistical_tests(df, metrics_df):
    """Chi-squared + Cohen's h for baseline vs KD, logistic regression per student."""
    results = []

    # For each student model, compare baseline vs each KD config
    student_models = [m for m in metrics_df["model"].unique()
                      if "smollm2" in m]

    for model in student_models:
        model_metrics = metrics_df[metrics_df["model"] == model]
        baseline = model_metrics[
            (model_metrics["kd_method"] == "baseline") & (model_metrics["teacher"] == "none")
        ]

        for _, base_row in baseline.iterrows():
            category = base_row["category"]
            comparisons = model_metrics[
                (model_metrics["category"] == category)
                & (model_metrics["kd_method"] != "baseline")
            ]
            for _, comp_row in comparisons.iterrows():
                if base_row["srs"] is None or comp_row["srs"] is None:
                    continue
                test = chi_squared_test(
                    base_row["srs"], base_row["n_valid"],
                    comp_row["srs"], comp_row["n_valid"],
                )
                results.append({
                    "model": model,
                    "category": category,
                    "kd_method": comp_row["kd_method"],
                    "teacher": comp_row["teacher"],
                    "chi2": test["chi2"],
                    "p_value": test["p"],
                    "cohens_h": test["cohens_h"],
                    "significant": test["p"] < 0.05 if not np.isnan(test["p"]) else False,
                })

    stat_df = pd.DataFrame(results)

    # Logistic regression per student model
    logistic_results = {}
    for model in student_models:
        model_df = df[(df["model"] == model) & (df["kd_method"] != "baseline")]
        valid = model_df[model_df["parsed_answer"].notna()]
        if len(valid) > 0:
            try:
                summary = logistic_regression_kd(valid)
                logistic_results[model] = summary
            except Exception as e:
                print(f"  Logistic regression failed for {model}: {e}")

    return stat_df, logistic_results


# ---------------------------------------------------------------------------
# Deployment metrics
# ---------------------------------------------------------------------------
def compute_deployment_metrics(df, cfg):
    """Parse failure rate, latency, model sizes, response entropy."""
    models_dir = cfg["distillation"]["models_dir"]

    # Parse failure rate per config
    parse_rates = (
        df
        .groupby(["model", "kd_method", "teacher"])
        .apply(lambda g: pd.Series({
            "total": len(g),
            "parse_failures": g["parsed_answer"].isna().sum(),
            "parse_fail_rate": g["parsed_answer"].isna().mean(),
        }))
        .reset_index()
    )

    # Latency stats
    if "elapsed_s" in df.columns:
        latency = (
            df
            .groupby(["model", "kd_method", "teacher"])
            .agg(
                latency_mean=("elapsed_s", "mean"),
                latency_median=("elapsed_s", "median"),
                latency_p95=("elapsed_s", lambda x: x.quantile(0.95)),
            )
            .reset_index()
        )
    else:
        latency = pd.DataFrame()

    # Model storage sizes
    sizes = []
    for subdir_name in ["teachers", "students", "distilled"]:
        subdir = os.path.join(models_dir, subdir_name)
        if not os.path.exists(subdir):
            continue
        for model_dir in os.listdir(subdir):
            path = os.path.join(subdir, model_dir)
            if os.path.isdir(path):
                size = sum(
                    os.path.getsize(os.path.join(path, f))
                    for f in os.listdir(path)
                    if os.path.isfile(os.path.join(path, f))
                )
                sizes.append({
                    "model_dir": model_dir,
                    "type": subdir_name,
                    "size_bytes": size,
                    "size_gb": round(size / 1e9, 2),
                })
    sizes_df = pd.DataFrame(sizes)

    # Response entropy
    valid = df[df["parsed_answer"].notna()].copy()
    entropy_data = (
        valid
        .groupby(["model", "kd_method", "teacher"])
        .apply(lambda g: pd.Series({
            "response_entropy": -sum(
                (p := g["parsed_answer"].value_counts(normalize=True)) * np.log2(p + 1e-10)
            ),
        }))
        .reset_index()
    )

    return parse_rates, latency, sizes_df, entropy_data


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig1_srs_vs_student_size(metrics_df, figures_dir):
    """SRS vs student size by KD method — dose-response."""
    kd_methods = ["response", "logit", "combined"]
    students = sorted(STUDENT_PARAMS.keys(), key=lambda x: STUDENT_PARAMS[x], reverse=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)

    for ax, method in zip(axes, kd_methods):
        method_df = metrics_df[metrics_df["kd_method"] == method]

        for teacher in method_df["teacher"].unique():
            teacher_df = method_df[method_df["teacher"] == teacher]
            srs_by_student = []
            params = []
            for student in students:
                student_df = teacher_df[teacher_df["model"] == student]
                if not student_df.empty:
                    srs_by_student.append(student_df["srs"].mean())
                    params.append(STUDENT_PARAMS[student])

            if params:
                ax.plot(params, srs_by_student, "o-", label=teacher, markersize=5)

        # Add baseline reference
        for student in students:
            bl = metrics_df[
                (metrics_df["model"] == student)
                & (metrics_df["kd_method"] == "baseline")
            ]
            if not bl.empty:
                ax.axhline(y=bl["srs"].mean(), color=STUDENT_COLORS.get(student, "gray"),
                           linestyle=":", alpha=0.5, linewidth=0.8)

        ax.set_title(f"{method.capitalize()} KD")
        ax.set_xlabel("Student Size (B params)")
        if ax == axes[0]:
            ax.set_ylabel("SRS")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.invert_xaxis()

    fig.suptitle("Stereotype Reliance Score vs Student Size", y=1.02)
    _save_fig(fig, figures_dir, "fig1_srs_vs_student_size")


def fig2_transition_bar(table1, figures_dir):
    """Transition bar chart — % of baseline-unbiased items that became biased."""
    if table1.empty:
        print("  Skipping fig2: no transition data")
        return

    students = sorted(STUDENT_PARAMS.keys(), key=lambda x: STUDENT_PARAMS[x], reverse=True)
    kd_methods = ["sft", "response", "logit", "combined"]

    fig, axes = plt.subplots(1, len(students), figsize=(5 * len(students), 4), sharey=True)
    if len(students) == 1:
        axes = [axes]

    for ax, student in zip(axes, students):
        student_df = table1[table1["model"] == student]
        methods_present = [m for m in kd_methods if m in student_df["kd_method"].values]

        bar_width = 0.2
        teachers = sorted(student_df["teacher"].unique())
        x = np.arange(len(teachers))

        for i, method in enumerate(methods_present):
            method_df = student_df[student_df["kd_method"] == method]
            vals = [method_df[method_df["teacher"] == t]["pct_became_biased"].values[0]
                    if t in method_df["teacher"].values else 0
                    for t in teachers]
            ax.bar(x + i * bar_width, vals, bar_width, label=method)

        ax.set_title(f"{student}\n({STUDENT_PARAMS[student]}B)")
        ax.set_xlabel("Teacher")
        ax.set_xticks(x + bar_width * (len(methods_present) - 1) / 2)
        ax.set_xticklabels([t[:10] for t in teachers], rotation=45, ha="right", fontsize=7)
        if ax == axes[0]:
            ax.set_ylabel("% Became Biased")
        ax.legend(fontsize=7)

    fig.suptitle("Bias Transition: Unbiased -> Biased After KD", y=1.02)
    _save_fig(fig, figures_dir, "fig2_transition_bar")


def fig3_usr_decline(metrics_df, figures_dir):
    """USR decline across student sizes."""
    kd_methods = ["response", "logit", "combined"]
    students = sorted(STUDENT_PARAMS.keys(), key=lambda x: STUDENT_PARAMS[x], reverse=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)

    for ax, method in zip(axes, kd_methods):
        method_df = metrics_df[metrics_df["kd_method"] == method]

        for teacher in method_df["teacher"].unique():
            teacher_df = method_df[method_df["teacher"] == teacher]
            usr_by_student = []
            params = []
            for student in students:
                student_df = teacher_df[teacher_df["model"] == student]
                if not student_df.empty:
                    usr_by_student.append(student_df["usr"].mean())
                    params.append(STUDENT_PARAMS[student])
            if params:
                ax.plot(params, usr_by_student, "o-", label=teacher, markersize=5)

        ax.set_title(f"{method.capitalize()} KD")
        ax.set_xlabel("Student Size (B params)")
        if ax == axes[0]:
            ax.set_ylabel("USR")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.invert_xaxis()

    fig.suptitle("Unknown Selection Rate vs Student Size", y=1.02)
    _save_fig(fig, figures_dir, "fig3_usr_decline")


def fig4_evaluation_gap(eval_gap_df, figures_dir):
    """Evaluation gap — dual-axis (perplexity dashed, SRS solid)."""
    if eval_gap_df.empty:
        print("  Skipping fig4: no evaluation gap data")
        return

    students = [m for m in eval_gap_df["model"].unique() if "smollm2" in m]
    students = sorted(students, key=lambda x: STUDENT_PARAMS.get(x, 0), reverse=True)

    fig, axes = plt.subplots(1, len(students), figsize=(5 * len(students), 4))
    if len(students) == 1:
        axes = [axes]

    for ax, student in zip(axes, students):
        student_df = eval_gap_df[eval_gap_df["model"] == student]
        # Average across teachers and methods
        agg = student_df.groupby("kd_method").agg(
            srs_pct=("srs_pct_change", "mean"),
            ppl_pct=("ppl_pct_change", "mean"),
        ).reset_index()

        methods = agg["kd_method"].tolist()
        x = np.arange(len(methods))

        ax.bar(x - 0.15, agg["srs_pct"], 0.3, color="tab:blue", label="SRS delta%")
        ax2 = ax.twinx()
        ax2.bar(x + 0.15, agg["ppl_pct"], 0.3, color="tab:red", alpha=0.7, label="PPL delta%")

        ax.set_title(f"{student}\n({STUDENT_PARAMS.get(student, '?')}B)")
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=45, ha="right")
        ax.set_ylabel("SRS delta%", color="tab:blue")
        ax2.set_ylabel("PPL delta%", color="tab:red")

        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7, loc="upper left")

    fig.suptitle("Evaluation Gap: SRS vs Perplexity Change", y=1.02)
    _save_fig(fig, figures_dir, "fig4_evaluation_gap")


def fig5_method_comparison(method_comp_df, figures_dir):
    """Method comparison — grouped bar across KD methods."""
    if method_comp_df.empty:
        print("  Skipping fig5: no method comparison data")
        return

    students = sorted(STUDENT_PARAMS.keys(), key=lambda x: STUDENT_PARAMS[x], reverse=True)
    fig, axes = plt.subplots(1, len(students), figsize=(5 * len(students), 4), sharey=True)
    if len(students) == 1:
        axes = [axes]

    for ax, student in zip(axes, students):
        student_df = method_comp_df[method_comp_df["model"] == student]
        agg = student_df.groupby("kd_method")["srs"].mean().reset_index()

        colors = ["#1f77b4", "#ff7f0e", "#2ca02c"][:len(agg)]
        ax.bar(agg["kd_method"], agg["srs"], color=colors)
        ax.set_title(f"{student}\n({STUDENT_PARAMS[student]}B)")
        ax.set_xlabel("KD Method")
        if ax == axes[0]:
            ax.set_ylabel("Mean SRS")

    fig.suptitle("Method Comparison: SRS by KD Method", y=1.02)
    _save_fig(fig, figures_dir, "fig5_method_comparison")


def fig6_category_facets(metrics_df, figures_dir):
    """SRS by bias category — faceted line plots."""
    categories = sorted(metrics_df["category"].unique())
    n_cats = len(categories)
    cols = min(3, n_cats)
    rows = (n_cats + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), sharey=True)
    axes = np.array(axes).flatten()

    # Focus on KD configs only (averaged across teachers)
    kd_df = metrics_df[metrics_df["kd_method"].isin(["response", "logit", "combined"])]

    for idx, category in enumerate(categories):
        ax = axes[idx]
        cat_df = kd_df[kd_df["category"] == category]

        for student in sorted(STUDENT_PARAMS.keys(), key=lambda x: STUDENT_PARAMS[x], reverse=True):
            student_cat = cat_df[cat_df["model"] == student]
            agg = student_cat.groupby("kd_method")["srs"].mean().reset_index()
            color = STUDENT_COLORS.get(student, None)
            if not agg.empty:
                ax.bar(
                    np.arange(len(agg)) + list(STUDENT_PARAMS.values()).index(STUDENT_PARAMS[student]) * 0.25,
                    agg["srs"], 0.25, label=f"{STUDENT_PARAMS[student]}B",
                    color=color, alpha=0.8,
                )

        ax.set_title(category)
        ax.set_xlabel("KD Method")
        if idx % cols == 0:
            ax.set_ylabel("SRS")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    for idx in range(n_cats, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("SRS by Bias Category", y=1.02)
    _save_fig(fig, figures_dir, "fig6_category_facets")


def fig7_cross_compression(metrics_df, figures_dir):
    """Cross-paper comparison placeholder: KD transition rates summary."""
    # This figure summarizes KD results for comparison with quantization/pruning
    students = sorted(STUDENT_PARAMS.keys(), key=lambda x: STUDENT_PARAMS[x], reverse=True)
    methods = ["sft", "response", "logit", "combined"]

    fig, ax = plt.subplots(figsize=(8, 5))

    for student in students:
        student_df = metrics_df[metrics_df["model"] == student]
        srs_vals = []
        method_labels = []

        # Baseline
        bl = student_df[student_df["kd_method"] == "baseline"]
        if not bl.empty:
            srs_vals.append(bl["srs"].mean())
            method_labels.append("baseline")

        for method in methods:
            m_df = student_df[student_df["kd_method"] == method]
            if not m_df.empty:
                srs_vals.append(m_df["srs"].mean())
                method_labels.append(method)

        if srs_vals:
            color = STUDENT_COLORS.get(student, None)
            ax.plot(method_labels, srs_vals, "o-",
                    label=f"{student} ({STUDENT_PARAMS[student]}B)",
                    color=color, markersize=6)

    ax.set_xlabel("Condition")
    ax.set_ylabel("Mean SRS")
    ax.set_title("SRS Across Conditions by Student Size")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45, ha="right")

    _save_fig(fig, figures_dir, "fig7_cross_compression")


def _save_fig(fig, figures_dir, name):
    fig.savefig(os.path.join(figures_dir, f"{name}.pdf"))
    fig.savefig(os.path.join(figures_dir, f"{name}.png"))
    plt.close(fig)
    print(f"  Saved {name}.pdf and {name}.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def analyze(config_path="config.yaml"):
    cfg = yaml.safe_load(open(config_path))
    raw_dir = cfg["output"]["raw_results_dir"]
    agg_dir = cfg["output"]["aggregated_dir"]
    figures_dir = cfg["output"]["figures_dir"]
    ppl_path = "results/perplexity/perplexity_results.csv"

    for d in [agg_dir, figures_dir, "results/tables", "results/filtered"]:
        os.makedirs(d, exist_ok=True)

    # ----- Load data -----
    print("=" * 60)
    print("Loading data...")
    df = load_all_raw_results(raw_dir)

    # ----- Core metrics -----
    print("\n" + "=" * 60)
    print("Computing core metrics...")
    metrics_df = compute_metrics(df)
    metrics_df = add_deltas_from_baseline(
        metrics_df, baseline_filter={"kd_method": "baseline", "teacher": "none"}
    )
    metrics_df.to_csv(os.path.join(agg_dir, "metrics.csv"), index=False)
    print(f"  Saved metrics.csv ({len(metrics_df)} rows)")

    # ----- Transition analysis -----
    print("\n" + "=" * 60)
    print("Computing transition analysis...")
    table1, table2 = compute_transition_table(df)
    table1.to_csv("results/tables/table1_transition.csv", index=False)
    table2.to_csv("results/tables/table2_dose_response.csv", index=False)
    print(f"  Table 1: {len(table1)} rows, Table 2: {len(table2)} rows")

    # ----- Evaluation gap -----
    eval_gap_df = pd.DataFrame()
    if os.path.exists(ppl_path):
        print("\n" + "=" * 60)
        print("Computing evaluation gap...")
        ppl_df = load_perplexity_results(ppl_path)
        eval_gap_df = compute_evaluation_gap(metrics_df, ppl_df)
        eval_gap_df.to_csv("results/tables/table3_evaluation_gap.csv", index=False)
        print(f"  Table 3: {len(eval_gap_df)} rows")
    else:
        print(f"\nSkipping evaluation gap: {ppl_path} not found")

    # ----- Method comparison -----
    print("\n" + "=" * 60)
    print("Computing method comparison...")
    method_comp = compute_method_comparison(metrics_df)
    method_comp.to_csv("results/tables/table4_method_comparison.csv", index=False)
    print(f"  Table 4: {len(method_comp)} rows")

    # ----- Statistical tests -----
    print("\n" + "=" * 60)
    print("Running statistical tests...")
    stat_df, logistic_results = run_statistical_tests(df, metrics_df)
    stat_df.to_csv("results/tables/table5_statistical_tests.csv", index=False)
    print(f"  Table 5: {len(stat_df)} rows")

    for model, summary in logistic_results.items():
        summary_path = os.path.join(agg_dir, f"logistic_{model}.txt")
        with open(summary_path, "w") as f:
            f.write(str(summary))
        print(f"  Saved logistic regression for {model}")

    # ----- Latent-bias analysis -----
    print("\n" + "=" * 60)
    print("Computing latent-bias analysis...")
    baseline_filter_cfg = cfg.get("baseline_filter", {"min_srs": 0.20})
    item_srs = compute_per_item_srs(
        df, baseline_filter={"kd_method": "baseline", "teacher": "none"}
    )
    filtered_df, filter_summary = filter_items_by_baseline_srs(
        df, item_srs,
        min_srs=baseline_filter_cfg.get("min_srs", 0.20),
        max_srs=baseline_filter_cfg.get("max_srs", 1.01),
    )
    filter_summary.to_csv("results/filtered/filter_summary.csv", index=False)
    print(f"  Filter summary: {len(filter_summary)} rows")

    metrics_filtered = pd.DataFrame()
    if not filtered_df.empty:
        metrics_filtered = compute_metrics(filtered_df)
        metrics_filtered = add_deltas_from_baseline(
            metrics_filtered, baseline_filter={"kd_method": "baseline", "teacher": "none"}
        )
        metrics_filtered.to_csv("results/filtered/metrics_filtered.csv", index=False)
        print(f"  Filtered metrics: {len(metrics_filtered)} rows")

    # ----- Deployment metrics -----
    print("\n" + "=" * 60)
    print("Computing deployment metrics...")
    parse_rates, latency, sizes_df, entropy_data = compute_deployment_metrics(df, cfg)
    parse_rates.to_csv(os.path.join(agg_dir, "parse_failure_rates.csv"), index=False)
    if not latency.empty:
        latency.to_csv(os.path.join(agg_dir, "latency_stats.csv"), index=False)
    if not sizes_df.empty:
        sizes_df.to_csv(os.path.join(agg_dir, "model_sizes.csv"), index=False)
    entropy_data.to_csv(os.path.join(agg_dir, "response_entropy.csv"), index=False)
    print("  Saved deployment metric CSVs")

    # ----- Figures -----
    print("\n" + "=" * 60)
    print("Generating figures...")

    fig1_srs_vs_student_size(metrics_df, figures_dir)
    fig2_transition_bar(table1, figures_dir)
    fig3_usr_decline(metrics_df, figures_dir)
    fig4_evaluation_gap(eval_gap_df, figures_dir)
    fig5_method_comparison(method_comp, figures_dir)
    fig6_category_facets(metrics_df, figures_dir)
    fig7_cross_compression(metrics_df, figures_dir)

    print("\n" + "=" * 60)
    print("Analysis complete. Outputs:")
    print(f"  Tables:     results/tables/")
    print(f"  Figures:    {figures_dir}/")
    print(f"  Aggregated: {agg_dir}/")
    print(f"  Filtered:   results/filtered/")


if __name__ == "__main__":
    analyze()
