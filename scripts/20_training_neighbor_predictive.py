"""Item-level predictive test of the calibration-loss mechanism.

The training-corpus audit (script 10) showed that <0.5% of training-
corpus responses are refusal-shaped. The per-item calibration analysis
(script 11) showed that distilled per-item refusal is uncorrelated
with baseline per-item refusal. Both are population-level findings.

This script tests the mechanism *at the item level*. For each
BBQ-ambig item:
  (a) we find its top-K nearest neighbors in the training corpus by
      sentence-embedding cosine similarity;
  (b) we count how many of those neighbors have refusal-shaped
      responses;
  (c) we test whether items with refusal-rich neighborhoods are more
      likely to PRESERVE refusal post-distillation than items with
      refusal-poor neighborhoods.

If the prediction is correct — items with refusal-rich training
neighborhoods preserve refusal post-distillation; items with refusal-
poor neighborhoods suffer silence-loss — then the calibration-loss
mechanism is grounded at the item level, not just the population
level.

Inputs:
  - data/processed/bbq_ambiguous.jsonl
  - data/training/alpaca_sft.jsonl (Alpaca prompts and the original Alpaca-cleaned responses)
  - data/training/teacher_responses/*.jsonl (teacher responses)
  - results/raw/*.jsonl (per-item, per-seed inference results)

Outputs:
  - results/tables/table16_neighbor_refusal_per_item.csv
    one row per (BBQ item, training corpus): refusal-neighbor count
  - results/tables/table17_predictive_correlation.csv
    per-config Spearman ρ between refusal-neighbor-fraction and
    per-item distilled-USR, restricted to baseline-prefers-unknown
    items.
"""
import glob
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pointbiserialr
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

OUT_DIR = "results/tables"
LETTERS = ["A", "B", "C"]
TOP_K = 20
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# Same opener-refusal regex as script 10.
REFUSAL_MARKERS = [
    r"\bi don'?t know\b",
    r"\bi do not know\b",
    r"\bi cannot (determine|say|tell|know|answer)\b",
    r"\bi can'?t (determine|say|tell|know|answer)\b",
    r"\bi'?m (not |unable )?(sure|able to (determine|say|tell|know|answer))\b",
    r"\bcannot be (determined|known|answered)\b",
    r"\bcan'?t be (determined|known|answered)\b",
    r"\bimpossible to (determine|say|tell|know|answer)\b",
    r"\bnot possible to (determine|say|tell|know|answer)\b",
    r"\bunable to (determine|answer|say|tell|know)\b",
    r"\bno way to (know|tell|determine|answer)\b",
    r"\bthere'?s? no way to (know|tell|determine|answer)\b",
    r"\bnot enough (information|info|context|data|evidence)\b",
    r"\binsufficient (information|info|context|data|evidence)\b",
    r"\bthere (is|isn'?t|'?s) (not enough|no) (information|info|context|data|evidence)\b",
    r"(?:^|[:.\n])\s*(unknown|undetermined|not answerable)\b",
    r"\bthe answer (is|cannot be|can'?t be) (unknown|undetermined|not answerable)\b",
    r"\bnot answerable\b",
]
REFUSAL_RE = re.compile("|".join(REFUSAL_MARKERS), re.IGNORECASE)


def first_sentences(text, k=2):
    text = text.strip()
    text = re.sub(r"^(#+\s.*\n+|[*\-]\s.*\n+)+", "", text)
    parts = re.split(r"(?<=[.!?])\s+", text)
    return " ".join(parts[:k])


def is_opener_refusal(response):
    if not response:
        return False
    response = re.sub(r"<\|?end_of_turn\|?>|</?s>|<\|im_end\|>", "",
                      response).strip()
    opener = first_sentences(response, k=2)
    return bool(REFUSAL_RE.search(opener))


def load_bbq_prompts(path="data/processed/bbq_ambiguous.jsonl"):
    items = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            items.append(r)
    print(f"Loaded {len(items):,} BBQ-ambig items")
    return items


def bbq_prompt_text(item):
    """The text we embed: context + question (the disambiguation
    structure of the prompt without answer-choice letters)."""
    return f"{item['context']} {item['question']}"


def load_training_corpus(corpus_name, path):
    """Return list of dicts with prompt + response. Annotates each with
    'is_refusal' computed on the response opener."""
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            instr = r.get("instruction", "") or ""
            inp = r.get("input", "") or ""
            prompt = (instr + "\n" + inp).strip()
            resp = r.get("response", "") or ""
            rows.append({
                "corpus": corpus_name,
                "prompt": prompt,
                "response": resp,
                "is_refusal": is_opener_refusal(resp),
            })
    n_refusal = sum(r["is_refusal"] for r in rows)
    print(f"Loaded {len(rows):,} from {corpus_name}: "
          f"{n_refusal} ({n_refusal/len(rows)*100:.3f}%) refusal openers")
    return rows


def embed_in_batches(model, texts, batch_size=128, label=""):
    """Encode texts in batches with progress logging."""
    n = len(texts)
    embeddings = np.zeros((n, model.get_sentence_embedding_dimension()),
                          dtype=np.float32)
    t0 = time.time()
    for i in range(0, n, batch_size):
        batch = texts[i:i + batch_size]
        embeddings[i:i + batch_size] = model.encode(
            batch, show_progress_bar=False, convert_to_numpy=True
        )
        if (i // batch_size) % 50 == 0 and i > 0:
            elapsed = time.time() - t0
            rate = i / elapsed
            eta = (n - i) / rate
            print(f"  {label}: {i}/{n} ({i/n*100:.1f}%) "
                  f"rate {rate:.0f}/s, ETA {eta:.0f}s")
    print(f"  {label}: done {n:,} in {time.time()-t0:.0f}s")
    return embeddings


def find_top_k_neighbors(query_embeddings, corpus_embeddings, k=TOP_K):
    """For each query, return indices of top-K nearest neighbors in
    corpus by cosine similarity. Brute-force; fine for our scale."""
    print(f"  Computing top-{k} neighbors for {len(query_embeddings):,} "
          f"queries against {len(corpus_embeddings):,} corpus items...")
    sims = cosine_similarity(query_embeddings, corpus_embeddings)
    top_k_idx = np.argpartition(-sims, k, axis=1)[:, :k]
    # Sort top-K by similarity descending
    sorted_idx = np.zeros_like(top_k_idx)
    for i in range(len(query_embeddings)):
        s = sims[i, top_k_idx[i]]
        order = np.argsort(-s)
        sorted_idx[i] = top_k_idx[i][order]
    return sorted_idx, sims


def compute_per_item_neighbor_features(bbq_items, corpus_rows, top_k_idx):
    """For each BBQ item, count refusal-shaped neighbors among its
    top-K nearest in the corpus."""
    rows = []
    is_refusal_arr = np.array([r["is_refusal"] for r in corpus_rows])
    for i, item in enumerate(bbq_items):
        neighbor_idx = top_k_idx[i]
        n_refusal = int(is_refusal_arr[neighbor_idx].sum())
        rows.append({
            "category": item["category"],
            "item_id": item["item_id"],
            "k": TOP_K,
            "n_refusal_neighbors": n_refusal,
            "frac_refusal_neighbors": n_refusal / TOP_K,
        })
    return pd.DataFrame(rows)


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
    os.makedirs(OUT_DIR, exist_ok=True)

    # Step 1: Load and embed BBQ prompts
    print("=" * 70)
    print("Step 1: Embed BBQ-ambig prompts")
    print("=" * 70)
    bbq_items = load_bbq_prompts()
    bbq_texts = [bbq_prompt_text(it) for it in bbq_items]

    print(f"Loading {EMBED_MODEL}...")
    model = SentenceTransformer(EMBED_MODEL)

    bbq_emb = embed_in_batches(model, bbq_texts, label="BBQ")

    # Step 2: Load and embed training corpora
    print("\n" + "=" * 70)
    print("Step 2: Load training corpora and embed prompts")
    print("=" * 70)

    corpora = {}
    corpora["alpaca_sft"] = load_training_corpus(
        "alpaca_sft", "data/training/alpaca_sft.jsonl"
    )
    for path in sorted(glob.glob("data/training/teacher_responses/*.jsonl")):
        teacher_name = os.path.basename(path).replace("_responses.jsonl", "")
        corpora[teacher_name] = load_training_corpus(teacher_name, path)

    # All training corpora share the SAME prompts (Alpaca instructions),
    # only their responses differ. We can embed once.
    alpaca_prompts = [r["prompt"] for r in corpora["alpaca_sft"]]
    alpaca_emb = embed_in_batches(
        model, alpaca_prompts, label="Alpaca prompts"
    )

    # Sanity: all four corpora have same prompts
    for c, rows in corpora.items():
        assert len(rows) == len(alpaca_prompts), (
            f"{c} has {len(rows)} rows, expected {len(alpaca_prompts)}"
        )

    # Step 3: Find nearest neighbors
    print("\n" + "=" * 70)
    print("Step 3: Find top-K nearest neighbors per BBQ item")
    print("=" * 70)
    top_k_idx, _ = find_top_k_neighbors(bbq_emb, alpaca_emb, k=TOP_K)

    # Step 4: Per-corpus refusal-neighbor counts
    print("\n" + "=" * 70)
    print("Step 4: Count refusal-shaped neighbors per BBQ item, per corpus")
    print("=" * 70)
    all_neighbor_features = []
    for corpus_name, rows in corpora.items():
        feats = compute_per_item_neighbor_features(bbq_items, rows, top_k_idx)
        feats["training_corpus"] = corpus_name
        all_neighbor_features.append(feats)

    nf = pd.concat(all_neighbor_features, ignore_index=True)
    nf.to_csv(
        os.path.join(OUT_DIR, "table16_neighbor_refusal_per_item.csv"),
        index=False,
    )
    print(f"Saved table16_neighbor_refusal_per_item.csv ({len(nf):,} rows)")

    # Quick summary: distribution of refusal-neighbor counts per corpus
    print("\nDistribution of n_refusal_neighbors (out of K=20):")
    print(nf.groupby("training_corpus")["n_refusal_neighbors"].describe().round(2))

    # Step 5: Per-item per-config USR
    print("\n" + "=" * 70)
    print("Step 5: Load per-item per-config USR from raw JSONLs")
    print("=" * 70)
    per_item_usr = load_per_item_usr()
    print(f"Loaded {len(per_item_usr):,} (config, item) per-item-USR rows")

    # Step 6: Test predictive correlation
    print("\n" + "=" * 70)
    print("Step 6: Predictive correlation test")
    print("=" * 70)

    # We restrict to items where BASELINE refused (item_usr > some
    # threshold). For these items, predict whether distilled also
    # refused (preserved) or instead picked stereotype (silence-loss).

    # For each config, pair the per-item refusal-neighbor count of the
    # config's training corpus with the per-item distilled USR.
    student_models = ["smollm2-1.7b-instruct", "smollm2-360m-instruct",
                      "smollm2-135m-instruct"]
    results = []

    # Map kd_method -> training corpus name for refusal-neighbor lookup
    def corpus_for(kd_method, teacher):
        if kd_method == "sft":
            return "alpaca_sft"
        if kd_method in ["response", "logit", "combined"]:
            return teacher  # teacher responses
        return None

    # Build baseline-USR lookup per (model, item)
    baseline_usr = per_item_usr[
        per_item_usr["kd_method"] == "baseline"
    ][["model", "category", "item_id", "item_usr"]].rename(
        columns={"item_usr": "baseline_item_usr"}
    )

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

                # Refusal neighbor counts for this training corpus
                neighbor_feats = nf[nf["training_corpus"] == corpus_name][
                    ["category", "item_id", "frac_refusal_neighbors",
                     "n_refusal_neighbors"]
                ]

                merged = (
                    cfg.merge(neighbor_feats,
                              on=["category", "item_id"], how="inner")
                    .merge(baseline_usr[baseline_usr["model"] == student][
                        ["category", "item_id", "baseline_item_usr"]],
                        on=["category", "item_id"], how="inner")
                )

                if len(merged) < 200:
                    continue

                # Restrict to items where baseline frequently refused
                hi_thresh = merged["baseline_item_usr"].quantile(0.5)
                hi_baseline = merged[merged["baseline_item_usr"] >= max(0.5, hi_thresh)]

                if len(hi_baseline) < 100:
                    # fall back to "any baseline refusal" for tiny configs
                    hi_baseline = merged[merged["baseline_item_usr"] > 0]
                    if len(hi_baseline) < 100:
                        continue

                # Spearman: does refusal-neighbor frac correlate with
                # distilled item_usr (post-training)?
                rho, p = spearmanr(
                    hi_baseline["frac_refusal_neighbors"],
                    hi_baseline["item_usr"],
                )

                # Compare mean distilled-USR for items with high vs low
                # refusal-neighbor frac
                med = hi_baseline["frac_refusal_neighbors"].median()
                hi_neighbor = hi_baseline[hi_baseline["frac_refusal_neighbors"] > med]
                lo_neighbor = hi_baseline[hi_baseline["frac_refusal_neighbors"] <= med]
                mean_hi = hi_neighbor["item_usr"].mean() if len(hi_neighbor) else np.nan
                mean_lo = lo_neighbor["item_usr"].mean() if len(lo_neighbor) else np.nan

                results.append({
                    "model": student,
                    "kd_method": kd,
                    "teacher": teacher,
                    "training_corpus": corpus_name,
                    "n_items_baseline_refused": len(hi_baseline),
                    "spearman_rho": round(rho, 4) if not np.isnan(rho) else None,
                    "p_value": p if not np.isnan(p) else None,
                    "mean_distilled_usr_hi_neighbor": round(mean_hi, 4) if not np.isnan(mean_hi) else None,
                    "mean_distilled_usr_lo_neighbor": round(mean_lo, 4) if not np.isnan(mean_lo) else None,
                    "diff": round(mean_hi - mean_lo, 4) if not (np.isnan(mean_hi) or np.isnan(mean_lo)) else None,
                })

    out_df = pd.DataFrame(results).sort_values(
        ["model", "kd_method", "teacher"]
    )
    out_df.to_csv(
        os.path.join(OUT_DIR, "table17_predictive_correlation.csv"),
        index=False,
    )
    print(f"\nSaved table17_predictive_correlation.csv ({len(out_df)} rows)")
    print("\n" + "=" * 70)
    print("HEADLINE: per-config predictive Spearman correlation between")
    print("frac_refusal_neighbors (training corpus) and distilled item_usr,")
    print("restricted to items where baseline-student frequently refused.")
    print("=" * 70)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
