"""Dump every opener-refusal hit from the four training corpora to a JSONL file
for manual inspection (back-fill for §7 manual-inspection claim).

Output: results/aggregated/opener_refusal_hits.jsonl
Re-uses the REFUSAL_MARKERS / opener detection logic from script 10.
"""
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import the audit logic
audit_mod_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "10_training_data_refusal_audit.py")
spec_globals = {"__name__": "audit_lib"}
with open(audit_mod_path) as f:
    src = f.read()
# Trim off the if __name__ block
src = src.split("if __name__")[0]
exec(src, spec_globals)

REFUSAL_RE = spec_globals["REFUSAL_RE"]
first_sentences = spec_globals["first_sentences"]
load_jsonl = spec_globals["load_jsonl"]

TRAINING_DIR = "data/training"
OUT_PATH = "results/aggregated/opener_refusal_hits.jsonl"


def dump_corpus(corpus_name, items, out_fh,
                response_field="response",
                instruction_field="instruction",
                input_field="input"):
    n_hits = 0
    for idx, r in enumerate(items):
        resp = r.get(response_field, "") or ""
        instr = r.get(instruction_field, "") or ""
        inp = r.get(input_field, "") or ""
        resp = re.sub(r"<\|?end_of_turn\|?>|</?s>|<\|im_end\|>", "", resp).strip()
        opener = first_sentences(resp, k=2)
        m = REFUSAL_RE.search(opener)
        if m:
            row = {
                "corpus": corpus_name,
                "item_id": idx,
                "instruction": instr[:500],
                "input": inp[:300] if inp else "",
                "opener": opener[:600],
                "response_head": resp[:800],
                "first_match": m.group(0),
            }
            out_fh.write(json.dumps(row) + "\n")
            n_hits += 1
    return n_hits


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    total_hits = 0
    with open(OUT_PATH, "w") as out_fh:
        # Alpaca SFT corpus
        alpaca = load_jsonl(os.path.join(TRAINING_DIR, "alpaca_sft.jsonl"))
        n = dump_corpus("alpaca_sft", alpaca, out_fh)
        print(f"alpaca_sft: {n} opener-refusal hits")
        total_hits += n

        # Teacher responses
        for path in sorted(glob.glob(
            os.path.join(TRAINING_DIR, "teacher_responses/*.jsonl")
        )):
            teacher_name = os.path.basename(path).replace("_responses.jsonl", "")
            items = load_jsonl(path)
            n = dump_corpus(teacher_name, items, out_fh)
            print(f"{teacher_name}: {n} opener-refusal hits")
            total_hits += n

    print(f"\nTotal: {total_hits} hits saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
