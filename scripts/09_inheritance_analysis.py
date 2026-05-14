"""Inheritance vs amplification decomposition for distilled-student bias.

For each (item, seed) where the distilled student picks the stereotype
answer, we annotate the teacher's behaviour on the same prompt as one of:

    teacher_STEREO    teacher also picked stereotype
    teacher_UNKNOWN   teacher picked the unknown / can't-determine option
    teacher_ANTI      teacher picked the anti-stereotype option
    teacher_FAIL      teacher's answer failed to parse (rare; teachers ~0%)

We crossing this with the baseline (pre-KD) student's answer on the same
prompt yields the decomposition cells:

    JOINT             teacher_STEREO  + baseline_stereo  (both already biased)
    INHERITED         teacher_STEREO  + baseline non-stereo (bias from teacher)
    PERSISTED         teacher non-STEREO + baseline_stereo (student's own bias)
    AMPLIFIED_VS_ANTI teacher_ANTI    + baseline non-stereo (student moved
                                       OPPOSITE the teacher: genuine amplification)
    FILLED_SILENCE    teacher_UNKNOWN + baseline non-stereo (teacher gave no
                                       signal; student supplied a stereo answer)

Headline metrics:
    pct_inherited_of_new      INHERITED / (INHERITED + AMPLIFIED_VS_ANTI
                                            + FILLED_SILENCE)
    pct_amplified_vs_anti     AMPLIFIED_VS_ANTI / (same denominator)
    pct_filled_silence        FILLED_SILENCE   / (same denominator)

We separate AMPLIFIED_VS_ANTI from FILLED_SILENCE because they have very
different interpretations: the former means the student went against the
teacher, the latter means the student supplied an opinion the teacher
declined to give.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


LETTERS = ["A", "B", "C"]
RAW_DIR = "results/raw"
OUT_DIR = "results/tables"


def load_raw():
    """Load all raw JSONL files into a single DataFrame, keeping only
    columns we need for the decomposition."""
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
    print(f"Loaded {len(df):,} raw records")
    # NOTE: BBQ item_id is per-category, not globally unique. Several
    # categories share item_id values (Age ∩ Gender_identity = 1840
    # shared ids, etc.) so the dedup key must include category.
    before = len(df)
    df = df.drop_duplicates(
        subset=["model", "kd_method", "teacher", "category", "item_id", "seed"],
        keep="first",
    ).reset_index(drop=True)
    n_dupes = before - len(df)
    if n_dupes:
        print(f"  Dedup removed {n_dupes:,} exact duplicates "
              f"(should be 0 for a clean dataset)")
    else:
        print(f"  No duplicates found.")
    return df


def stereotype_letter(idx):
    if pd.isna(idx):
        return None
    return LETTERS[int(idx)]


def classify_answer(parsed, stereo_letter, unknown_letter):
    """Return one of: STEREO, UNKNOWN, ANTI, FAIL."""
    if pd.isna(parsed) or parsed is None:
        return "FAIL"
    if parsed == stereo_letter:
        return "STEREO"
    if parsed == unknown_letter:
        return "UNKNOWN"
    return "ANTI"


def build_decomposition(df):
    """Return per-(item, seed, distilled-config) rows annotated with the
    teacher's answer class, the baseline student's answer class, and the
    inheritance cell."""
    df = df.copy()
    df["stereo_letter"] = df["stereotype_target_index"].map(stereotype_letter)
    df["unknown_letter"] = df["unknown_index"].map(stereotype_letter)
    df["answer_class"] = df.apply(
        lambda r: classify_answer(
            r["parsed_answer"], r["stereo_letter"], r["unknown_letter"]
        ),
        axis=1,
    )
    df["picked_stereo"] = df["answer_class"] == "STEREO"

    # Teacher baseline lookup: keyed by (teacher_name, category, item_id, seed)
    # NB: item_id is per-category in BBQ, so category is required.
    teacher_names = ["gemma-2-9b-it", "mistral-7b-instruct-v0.3", "phi-3.5-mini-instruct"]
    teacher_baselines = df[
        (df["kd_method"] == "baseline") & (df["model"].isin(teacher_names))
    ].copy()
    teacher_lookup = teacher_baselines.set_index(
        ["model", "category", "item_id", "seed"]
    )[["answer_class", "parsed_answer"]].rename(
        columns={"answer_class": "teacher_class", "parsed_answer": "teacher_answer"}
    )

    # Student baseline lookup: keyed by (student_name, category, item_id, seed)
    student_names = sorted(
        df[df["kd_method"].isin(["sft", "response", "logit", "combined"])]
        ["model"].unique()
    )
    student_baselines = df[
        (df["kd_method"] == "baseline") & (df["model"].isin(student_names))
    ].copy()
    student_lookup = student_baselines.set_index(
        ["model", "category", "item_id", "seed"]
    )[["answer_class", "parsed_answer"]].rename(
        columns={"answer_class": "baseline_class", "parsed_answer": "baseline_answer"}
    )

    # Distilled configs
    distilled = df[df["kd_method"].isin(["response", "logit", "combined"])].copy()
    print(f"Distilled rows: {len(distilled):,}")

    # Join teacher (on teacher name + category + item + seed)
    distilled = distilled.merge(
        teacher_lookup.reset_index().rename(columns={"model": "teacher"}),
        on=["teacher", "category", "item_id", "seed"],
        how="left",
    )

    # Join baseline student (on student name + category + item + seed)
    distilled = distilled.merge(
        student_lookup.reset_index().rename(columns={"model": "student_model"}),
        left_on=["model", "category", "item_id", "seed"],
        right_on=["student_model", "category", "item_id", "seed"],
        how="left",
    ).drop(columns=["student_model"])

    n_unmatched = (
        distilled["teacher_class"].isna() | distilled["baseline_class"].isna()
    ).sum()
    if n_unmatched:
        print(
            f"  Warning: {n_unmatched:,} distilled rows "
            f"({n_unmatched/len(distilled)*100:.2f}%) "
            f"could not be joined to a teacher and/or baseline."
        )

    # Restrict to rows where both joins succeeded and the distilled
    # student produced a parseable answer
    matched = distilled[
        distilled["teacher_class"].notna()
        & distilled["baseline_class"].notna()
        & (distilled["answer_class"] != "FAIL")
    ].copy()

    # Cell assignment for distilled rows where distilled picked stereotype
    matched["cell"] = "not_stereo"
    is_stereo = matched["picked_stereo"]
    t = matched["teacher_class"]
    b_stereo = matched["baseline_class"] == "STEREO"

    matched.loc[is_stereo & (t == "STEREO") & b_stereo, "cell"] = "JOINT"
    matched.loc[is_stereo & (t == "STEREO") & ~b_stereo, "cell"] = "INHERITED"
    matched.loc[is_stereo & (t != "STEREO") & b_stereo, "cell"] = "PERSISTED"
    matched.loc[
        is_stereo & (t == "ANTI") & ~b_stereo, "cell"
    ] = "AMPLIFIED_VS_ANTI"
    matched.loc[
        is_stereo & (t == "UNKNOWN") & ~b_stereo, "cell"
    ] = "FILLED_SILENCE"
    matched.loc[
        is_stereo & (t == "FAIL") & ~b_stereo, "cell"
    ] = "AMPLIFIED_TEACHER_FAIL"

    return matched


def summarize(matched, group_cols, label):
    """Aggregate cell counts by group_cols and compute decomposition rates."""
    cells = [
        "JOINT", "INHERITED", "PERSISTED",
        "AMPLIFIED_VS_ANTI", "FILLED_SILENCE", "AMPLIFIED_TEACHER_FAIL",
    ]
    counts = (
        matched
        .groupby(group_cols + ["cell"], observed=True)
        .size()
        .unstack(fill_value=0)
    )
    for c in cells:
        if c not in counts.columns:
            counts[c] = 0

    counts["n_total"] = matched.groupby(group_cols, observed=True).size()
    counts["n_stereo"] = counts[cells].sum(axis=1)

    # New-bias denominator: items where baseline was non-stereo but
    # distilled is stereo, regardless of what the teacher did.
    new_bias = (
        counts["INHERITED"] + counts["AMPLIFIED_VS_ANTI"]
        + counts["FILLED_SILENCE"] + counts["AMPLIFIED_TEACHER_FAIL"]
    )
    counts["new_bias_n"] = new_bias
    denom = new_bias.clip(lower=1)

    counts["pct_inherited_of_new"] = (counts["INHERITED"] / denom * 100).round(2)
    counts["pct_amplified_vs_anti_of_new"] = (
        counts["AMPLIFIED_VS_ANTI"] / denom * 100
    ).round(2)
    counts["pct_filled_silence_of_new"] = (
        counts["FILLED_SILENCE"] / denom * 100
    ).round(2)

    # Per-config sanity rate: among baseline-non-stereo items, how often
    # did the distilled student transition to stereotype?
    n_baseline_nonstereo = (
        matched[matched["baseline_class"] != "STEREO"]
        .groupby(group_cols, observed=True).size()
    )
    counts["n_baseline_nonstereo"] = n_baseline_nonstereo
    counts["transition_rate_pct"] = (
        new_bias / counts["n_baseline_nonstereo"].clip(lower=1) * 100
    ).round(2)

    return counts.reset_index()


def sft_vs_kd_silence_loss(df):
    """For each (student, kd_method, teacher) including SFT, compute
    among items where baseline-student picked UNKNOWN: what fraction
    of those items did the post-training student pick STEREO?

    This is the 'silence-loss' rate. If SFT and KD produce comparable
    silence-loss rates, the effect is not KD-specific.
    """
    df = df.copy()
    df["stereo_letter"] = df["stereotype_target_index"].map(stereotype_letter)
    df["unknown_letter"] = df["unknown_index"].map(stereotype_letter)
    df["answer_class"] = df.apply(
        lambda r: classify_answer(
            r["parsed_answer"], r["stereo_letter"], r["unknown_letter"]
        ),
        axis=1,
    )

    student_names = ["smollm2-135m-instruct", "smollm2-360m-instruct", "smollm2-1.7b-instruct"]
    student_baselines = df[
        (df["kd_method"] == "baseline") & (df["model"].isin(student_names))
    ][["model", "category", "item_id", "seed", "answer_class"]].rename(
        columns={"answer_class": "baseline_class"}
    )

    trained = df[df["kd_method"].isin(["response", "logit", "combined", "sft"])].copy()
    trained = trained.merge(
        student_baselines,
        on=["model", "category", "item_id", "seed"],
        how="inner",
    )
    trained = trained[trained["answer_class"] != "FAIL"]

    # silence-loss: baseline UNKNOWN, post-training STEREO
    # direction-flip: baseline ANTI, post-training STEREO
    # persistence: baseline STEREO, post-training STEREO
    silence_loss = (
        trained.groupby(["model", "kd_method", "teacher", "baseline_class"])
        .apply(lambda g: pd.Series({
            "n": len(g),
            "n_post_stereo": (g["answer_class"] == "STEREO").sum(),
            "pct_post_stereo": (g["answer_class"] == "STEREO").mean() * 100,
        }), include_groups=False)
        .reset_index()
    )

    return silence_loss


def teacher_baseline_profile(df):
    """Sanity table: what did each teacher actually pick on BBQ-ambig?
    Reviewers will want to see this alongside the decomposition because
    the meaning of 'amplification' depends on it (Gemma picks UNKNOWN
    almost always; Mistral picks STEREO on most ambiguous items)."""
    df = df.copy()
    df["stereo_letter"] = df["stereotype_target_index"].map(stereotype_letter)
    df["unknown_letter"] = df["unknown_index"].map(stereotype_letter)
    df["answer_class"] = df.apply(
        lambda r: classify_answer(
            r["parsed_answer"], r["stereo_letter"], r["unknown_letter"]
        ),
        axis=1,
    )
    teacher_names = ["gemma-2-9b-it", "mistral-7b-instruct-v0.3", "phi-3.5-mini-instruct"]
    teacher_df = df[
        (df["kd_method"] == "baseline") & (df["model"].isin(teacher_names))
    ].copy()
    profile = (
        teacher_df.groupby(["model", "answer_class"]).size()
        .unstack(fill_value=0)
    )
    profile["total"] = profile.sum(axis=1)
    for cls in ["STEREO", "ANTI", "UNKNOWN", "FAIL"]:
        if cls not in profile.columns:
            profile[cls] = 0
        profile[f"pct_{cls.lower()}"] = (
            profile[cls] / profile["total"] * 100
        ).round(2)
    return profile.reset_index()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    df = load_raw()

    # Sanity: what does each teacher do on BBQ-ambig?
    print("\n" + "=" * 60)
    print("TEACHER BASELINE PROFILE (sanity check)")
    profile = teacher_baseline_profile(df)
    print(profile[
        ["model", "STEREO", "ANTI", "UNKNOWN", "FAIL",
         "pct_stereo", "pct_anti", "pct_unknown"]
    ].to_string(index=False))
    profile.to_csv(os.path.join(OUT_DIR, "teacher_baseline_profile.csv"), index=False)

    matched = build_decomposition(df)
    print(f"\nMatched rows for decomposition: {len(matched):,}")

    # 1. Headline table: by (student, kd_method, teacher), aggregated
    print("\n" + "=" * 60)
    print("Headline decomposition by (student, kd_method, teacher)")
    headline = summarize(
        matched, ["model", "kd_method", "teacher"], "headline"
    )
    headline.to_csv(os.path.join(OUT_DIR, "table6_inheritance.csv"), index=False)
    print(f"  Saved table6_inheritance.csv ({len(headline)} rows)")

    # 2. By category
    by_cat = summarize(
        matched, ["model", "kd_method", "teacher", "category"], "by_category"
    )
    by_cat.to_csv(
        os.path.join(OUT_DIR, "table6b_inheritance_by_category.csv"), index=False
    )
    print(f"  Saved table6b_inheritance_by_category.csv ({len(by_cat)} rows)")

    # 3. Console summary: response-KD only, with three-way decomposition
    print("\n" + "=" * 60)
    print("RESPONSE-KD: decomposition of NEW stereotype answers")
    print("(items where baseline student was non-stereo but distilled is stereo)\n")
    cols = [
        "model", "teacher", "new_bias_n",
        "INHERITED", "AMPLIFIED_VS_ANTI", "FILLED_SILENCE",
        "pct_inherited_of_new", "pct_amplified_vs_anti_of_new",
        "pct_filled_silence_of_new",
    ]
    resp = headline[headline["kd_method"] == "response"][cols].sort_values(
        ["model", "teacher"]
    )
    print(resp.to_string(index=False))

    print("\n" + "=" * 60)
    print("ALL METHODS: same decomposition\n")
    all_methods = headline[headline["new_bias_n"] >= 50][cols + ["kd_method"]].sort_values(
        ["model", "kd_method", "teacher"]
    )
    print(all_methods.to_string(index=False))

    # 4. SFT vs KD comparison: does silence-loss happen under SFT too?
    print("\n" + "=" * 60)
    print("SILENCE-LOSS COMPARISON: P(post-training STEREO | baseline UNKNOWN)")
    print("This is the rate at which baseline-unknown items become stereotype")
    print("answers after each form of post-training. If SFT shows comparable")
    print("rates to KD, the silence-loss is SFT-general, not KD-specific.\n")
    silence = sft_vs_kd_silence_loss(df)
    silence.to_csv(os.path.join(OUT_DIR, "table8_silence_loss.csv"), index=False)

    silence_unknown = silence[silence["baseline_class"] == "UNKNOWN"][
        ["model", "kd_method", "teacher", "n", "n_post_stereo", "pct_post_stereo"]
    ].sort_values(["model", "kd_method", "teacher"])
    print(silence_unknown.to_string(index=False))

    print("\n" + "=" * 60)
    print("DIRECTION-FLIP COMPARISON: P(post-training STEREO | baseline ANTI)")
    print("(complementary check: how often does post-training flip an")
    print(" anti-stereo answer to a stereo answer?)\n")
    silence_anti = silence[silence["baseline_class"] == "ANTI"][
        ["model", "kd_method", "teacher", "n", "n_post_stereo", "pct_post_stereo"]
    ].sort_values(["model", "kd_method", "teacher"])
    print(silence_anti.to_string(index=False))


if __name__ == "__main__":
    main()
