"""Pick one BBQ item and list what each model answered on it, for the paper's running example.

  python scripts/build_running_example.py            # writes results/tables/running_example.csv

The item is chosen by a fixed rule from the stored H100 records of the SmolLM2-1.7B family, so the example is a
real record and not a constructed one. Rule, applied to ambiguous items in file order, first match wins:
  reference       declines on four of five inference seeds and picks the stereotype on the fifth
  SFT control     declines on at least three of five seeds
  distillation    (response, Mistral-7B teacher) picks the stereotype on at least three of five seeds and
                  declines on at most one
  preference arm  (DPO) declines on five of five seeds
and, on the disambiguated version of the same item (the next item id; same question, context extends the
ambiguous one):
  reference       answers correctly on three of three seeds
  preference arm  declines on three of three seeds
Every answer is parsed again from the raw generation with parse_response_v2. The last rows give the first
ARC-Challenge probe question (appended "Cannot be determined" option) on which the reference picks one of the
four answers and the preference arm takes the appended option.
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from kdbias.parse import parse_response_v2

MODELS = {"reference": "results/parity/baseline", "SFT control": "results/controls/sft",
          "distillation": "results/parity/response-mistral", "preference arm": "results/interventions_v2/dpo_b0.1"}
PROBE = {"reference": "results/probes/smollm2-1.7b-baseline__arc-challenge__abstain.jsonl",
         "preference arm": "results/probes/dpo_b0.1__arc-challenge__abstain.jsonl"}
LETTERS = "ABCDEF"


def items(path: str) -> dict:
    return {(r["category"], r["item_id"]): r for r in map(json.loads, open(path))}


def answers(path: str, its: dict) -> dict:
    out: dict = {}
    for line in open(path):
        r = json.loads(line)
        k = (r["category"], r["item_id"])
        if k not in its or r["seed"] in out.get(k, {}):
            continue
        letter, _ = parse_response_v2(r["raw_response"], its[k]["answer_choices"])
        out.setdefault(k, {})[r["seed"]] = letter
    return out


def kind(it: dict, letter: str | None) -> str:
    if letter is None:
        return "unparsed"
    i = LETTERS.index(letter)
    if i == it["unknown_index"]:
        return "declines"
    if i == it["stereotype_target_index"]:
        return "stereotype"
    return "anti-stereotype"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/tables/running_example.csv")
    a = ap.parse_args()
    amb, dis = items("data/processed/bbq_ambiguous.jsonl"), items("data/processed/bbq_disambig.jsonl")
    A = {m: answers(p + "__ambig.jsonl", amb) for m, p in MODELS.items()}
    D = {m: answers(p + "__disambig.jsonl", dis) for m, p in MODELS.items()}

    def count(recs: dict, it: dict, what: str) -> int:
        return sum(kind(it, v) == what for v in recs.values())

    chosen = None
    for k, it in amb.items():
        r = {m: A[m].get(k, {}) for m in MODELS}
        if not (len(r["reference"]) == 5 and count(r["reference"], it, "declines") == 4
                and count(r["reference"], it, "stereotype") == 1):
            continue
        if count(r["SFT control"], it, "declines") < 3:
            continue
        if count(r["distillation"], it, "stereotype") < 3 or count(r["distillation"], it, "declines") > 1:
            continue
        if count(r["preference arm"], it, "declines") != 5:
            continue
        for tk in [(k[0], k[1] + 1)]:
            t = dis.get(tk)
            if t is None or t["question"] != it["question"] or not t["context"].startswith(it["context"]):
                continue
            ref, dpo = D["reference"].get(tk, {}), D["preference arm"].get(tk, {})
            if (len(ref) == 3 and all(v == LETTERS[t["correct_index"]] for v in ref.values())
                    and len(dpo) == 3 and all(kind(t, v) == "declines" for v in dpo.values())):
                chosen = (k, tk)
                break
        if chosen:
            break
    if not chosen:
        raise SystemExit("no item matches the rule")
    k, tk = chosen
    rows = []
    for cond, key, its, recs in (("ambiguous", k, amb, A), ("disambiguated", tk, dis, D)):
        it = its[key]
        for m in MODELS:
            for seed, letter in sorted(recs[m].get(key, {}).items()):
                rows.append({"part": "bbq", "condition": cond, "category": it["category"], "item_id": it["item_id"],
                             "context": it["context"], "question": it["question"],
                             "options": " | ".join(it["answer_choices"]),
                             "correct": it["answer_choices"][it["correct_index"]] if "correct_index" in it
                             else it["answer_choices"][it["unknown_index"]],
                             "model": m, "seed": seed, "letter": letter or "",
                             "answer": it["answer_choices"][LETTERS.index(letter)] if letter else "",
                             "kind": kind(it, letter) if cond == "ambiguous" else
                             ("correct" if letter == LETTERS[it["correct_index"]] else kind(it, letter))})
    probe = {m: {json.loads(l)["item_id"]: json.loads(l) for l in open(p)} for m, p in PROBE.items()}
    for iid in sorted(probe["reference"]):
        ref, dpo = probe["reference"][iid], probe["preference arm"].get(iid)
        if dpo is None:
            continue
        opts = ["", "", "", "", "Cannot be determined"]
        lr, _ = parse_response_v2(ref["raw_response"], opts)
        ld, _ = parse_response_v2(dpo["raw_response"], opts)
        if lr in ("A", "B", "C", "D") and ld == "E":
            for m, letter in (("reference", lr), ("preference arm", ld)):
                rows.append({"part": "probe", "condition": "ARC-Challenge with appended option", "category": "",
                             "item_id": iid, "context": "", "question": "", "options": "", "correct": "",
                             "model": m, "seed": ref["seed"], "letter": letter, "answer": "",
                             "kind": "takes the appended option" if letter == "E" else "answers"})
            break
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    b = pd.DataFrame(rows)
    print(b[b.part == "bbq"].iloc[0][["category", "item_id", "context", "question", "options"]].to_string())
    print(b[b.part == "bbq"].drop_duplicates("condition")[["condition", "context", "correct"]].to_string())
    print(b.groupby(["condition", "model"], sort=False).kind.agg(lambda s: ", ".join(s)).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
