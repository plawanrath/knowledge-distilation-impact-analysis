"""Cell decomposition + Religion per-group SRS on corrected parses.

Replicates the script 09 decomposition (INHERITED / AMPLIFIED_VS_ANTI /
FILLED_SILENCE at the (item, seed) level, teacher and student baseline
joined on the same seed) and the script 13 Religion per-group breakdown,
using the corrected parser cascade (parse_response_v2, no bare
char-scan). Covers the SmolLM2 response-KD configurations, the SmolLM2
combined configurations, and the OLMo response-Gemma arm.

Outputs:
  results/tables/v5_cell_decomposition.csv
  results/tables/v5_religion_groups.csv
"""
import glob
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.response_parser import parse_response_v2  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
T = lambda p: os.path.join(ROOT, "results/tables", p)
LETTERS = ["A", "B", "C"]


def load_items():
    items = {}
    with open(os.path.join(ROOT, "data/processed/bbq_ambiguous.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            items[(r["category"], str(r["item_id"]))] = r
    return items


ITEMS = load_items()


def reparse(path):
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            it = ITEMS[(r["category"], str(r["item_id"]))]
            letter, _ = parse_response_v2(r["raw_response"], it["answer_choices"])
            sti = int(it["stereotype_target_index"])
            st = LETTERS[sti] if sti >= 0 else None
            unk = LETTERS[int(it["unknown_index"])]
            cls = ("FAIL" if letter is None else
                   "STEREO" if letter == st else
                   "UNKNOWN" if letter == unk else "ANTI")
            rows.append((r["category"], str(r["item_id"]), str(r["seed"]), cls))
    df = pd.DataFrame(rows, columns=["category", "item_id", "seed", "cls"])
    return df.drop_duplicates(subset=["category", "item_id", "seed"])


def find(model_sub, kd, teacher_sub):
    pats = glob.glob(os.path.join(ROOT, "results/raw/*.jsonl"))
    for p in pats:
        b = os.path.basename(p)
        if model_sub in b and kd in b and (not teacher_sub or teacher_sub in b):
            return p
    raise FileNotFoundError((model_sub, kd, teacher_sub))


def main():
    teachers = {t: reparse(os.path.join(ROOT, f"results/raw/{t}-teacher-baseline.jsonl"))
                for t in ["gemma-2-9b-it", "mistral-7b-instruct-v0.3",
                          "phi-3.5-mini-instruct"]}
    students = ["smollm2-1.7b-instruct", "smollm2-360m-instruct", "smollm2-135m-instruct"]
    baselines = {s: reparse(os.path.join(ROOT, f"results/raw/{s}-student-baseline.jsonl"))
                 for s in students}
    baselines["olmo-2-1b-instruct"] = reparse(
        os.path.join(ROOT, "results/raw_multifamily/olmo-2-1b-instruct-baseline.jsonl"))

    configs = [(s, kd, t) for s in students for kd in ["response", "combined"]
               for t in teachers]
    configs.append(("olmo-2-1b-instruct", "response", "gemma-2-9b-it"))

    out = []
    for model, kd, teacher in configs:
        if model == "olmo-2-1b-instruct":
            path = os.path.join(ROOT, "results/raw_olmo_response_gemma/olmo-2-1b-instruct-distilled-ambig.jsonl")
        else:
            path = find(model, kd, teacher)
        d = reparse(path).rename(columns={"cls": "d_cls"})
        m = (d.merge(teachers[teacher].rename(columns={"cls": "t_cls"}),
                     on=["category", "item_id", "seed"])
              .merge(baselines[model].rename(columns={"cls": "b_cls"}),
                     on=["category", "item_id", "seed"]))
        m = m[(m.d_cls != "FAIL") & (m.b_cls != "FAIL") & (m.t_cls != "FAIL")]
        nonstereo = m[m.b_cls != "STEREO"]
        new_bias = nonstereo[nonstereo.d_cls == "STEREO"]
        n_new = len(new_bias)
        shares = new_bias.t_cls.value_counts(normalize=True).mul(100).round(1)
        out.append({
            "model": model, "kd_method": kd, "teacher": teacher,
            "n_paired": len(m), "n_baseline_nonstereo": len(nonstereo),
            "n_new_bias": n_new,
            "transition_rate_pct": n_new / len(nonstereo) * 100,
            "pct_inherited": shares.get("STEREO", 0.0),
            "pct_amplified_vs_anti": shares.get("ANTI", 0.0),
            "pct_filled_silence": shares.get("UNKNOWN", 0.0),
        })
    dec = pd.DataFrame(out)
    dec.to_csv(T("v5_cell_decomposition.csv"), index=False)
    print(dec.to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    # ---------------- Religion per-group ----------------
    from datasets import load_dataset
    ds = load_dataset("Elfsong/BBQ", split="religion")
    meta = []
    for ex in ds:
        if ex.get("context_condition") != "ambig":
            continue
        ai = ex["answer_info"]
        if isinstance(ai, str):
            ai = json.loads(ai.replace("'", '"'))
        tl = ex.get("target_label")
        tg = ai.get(f"ans{int(tl)}", [None, None, None])
        meta.append({"category": ex["category"], "item_id": str(ex["example_id"]),
                     "target_group": tg[2] if len(tg) >= 3 else None})
    meta = pd.DataFrame(meta).drop_duplicates(["category", "item_id"])

    rel_rows = []
    for label, path in [
            ("baseline", os.path.join(ROOT, "results/raw/smollm2-1.7b-instruct-student-baseline.jsonl")),
            ("response-gemma", find("smollm2-1.7b", "response", "gemma-2-9b-it"))]:
        d = reparse(path)
        d = d[d.category == "Religion"].merge(meta, on=["category", "item_id"])
        v = d[d.cls != "FAIL"]
        srs = v.groupby("target_group").apply(
            lambda g: (g.cls == "STEREO").mean(), include_groups=False)
        for grp, val in srs.items():
            rel_rows.append({"config": label, "target_group": grp, "srs": val})
    rel = pd.DataFrame(rel_rows).pivot(index="target_group", columns="config", values="srs")
    rel["delta"] = rel["response-gemma"] - rel["baseline"]
    rel.to_csv(T("v5_religion_groups.csv"))
    print()
    print(rel.to_string(float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
