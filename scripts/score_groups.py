"""Per-category and per-target-group harm on the ambiguous split (existing raws, corrected parser).

  python scripts/score_groups.py \
      --baseline-ambig results/raw/smollm2-1.7b-instruct-student-baseline.jsonl \
      --ambig results/raw/smollm2-1.7b-instruct-sft.jsonl:sft \
      --ambig results/raw/smollm2-1.7b-instruct-response-mistral-7b-instruct-v0.3.jsonl:response-mistral \
      --ambig results/raw/smollm2-1.7b-instruct-response-gemma-2-9b-it.jsonl:response-gemma \
      --out results/tables/per_group_harm.csv

Per (config, level, name): items, baseline and post USR and SRS, unified silence-loss with Wilson
CI, and the new-stereotype transition rate with CI, ranked by silence-loss. Group labels come from
the upstream dataset's answer_info tags (cached in data/processed/bbq_groups.csv). When the
Religion groups overlap results/tables/v5_religion_groups.csv the SRS values are compared and printed.
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kdbias.analysis.grid import reparse_records  # noqa: E402
from kdbias.analysis.groups import per_group_harm  # noqa: E402
from kdbias.data.bbq import items_by_key, load_condition, load_group_metadata  # noqa: E402

RELIGION_REF = "results/tables/v5_religion_groups.csv"


def validate_religion(df: pd.DataFrame) -> None:
    if not os.path.exists(RELIGION_REF):
        return
    ref = pd.read_csv(RELIGION_REF)
    rel = df[(df.level == "group") & (df.category == "Religion")]
    if rel.empty:
        return
    print("\n[groups] Religion SRS check against v5_religion_groups.csv (baseline column):")
    m = rel.merge(ref, left_on="name", right_on="target_group")
    m["base_delta"] = (m.base_srs - m.baseline).abs()
    print(m[["config", "name", "base_srs", "baseline", "base_delta", "post_srs"]]
          .drop_duplicates(["name"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    worst = m.base_delta.max()
    print(f"[groups] max |baseline SRS delta| = {worst:.4f} ({'ok' if worst < 1e-3 else 'MISMATCH, inspect'})")
    gem = m[m.config.str.contains("gemma", case=False)]
    if not gem.empty:
        gem = gem.assign(post_delta=(gem.post_srs - gem["response-gemma"]).abs())
        print(f"[groups] response-gemma max |SRS delta| = {gem.post_delta.max():.4f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline-ambig", required=True)
    ap.add_argument("--ambig", action="append", required=True, help="path:label (repeatable)")
    ap.add_argument("--out", default="results/tables/per_group_harm.csv")
    ap.add_argument("--refresh-groups", action="store_true", help="re-read group labels from the dataset")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    configs = [tuple(x.rsplit(":", 1)) for x in a.ambig]
    if a.dry_run:
        print({"baseline": a.baseline_ambig, "configs": configs, "out": a.out})
        return 0
    items = items_by_key(load_condition("ambig"))
    groups = load_group_metadata(refresh=a.refresh_groups)
    base = reparse_records(a.baseline_ambig, items)
    frames = []
    for path, label in configs:
        post = reparse_records(path, items)
        frames.append(per_group_harm(base, post, groups, label))
        print(f"[groups] scored {label}")
    df = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    pd.set_option("display.width", 220)
    print(df[df.level == "group"].groupby("config").head(5)[
        ["config", "category", "name", "n_items", "base_usr", "post_usr", "silence_loss_pct", "silence_lo",
         "silence_hi", "transition_pct"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    validate_religion(df)
    print(f"[groups] wrote {a.out} ({len(df)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
