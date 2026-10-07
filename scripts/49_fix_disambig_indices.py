"""V6: fix corrupted index fields in data/processed/bbq_disambig.jsonl.

Bug (scripts/14_prepare_bbq_disambig.py): the unknown-marker list missed
"Cannot answer" / "Can't answer" (and "No answer"), and the fallback set
unknown_idx = answer_label, i.e. the CORRECT answer's index. On the
ambiguous file the fallback coincidentally lands on the true unknown
(unknown is correct there), so ambig is clean; on disambig it corrupts
unknown_index / anti_stereotype_target_index (and the derived subsets)
for every item whose unknown text used those phrasings: 2,424 of 12,148.

Fix: rebuild index fields from the HF answer_info group tag ("unknown"),
which is authoritative. answer_choices order, item_id, context, question,
and correct_index (= answer_label) are preserved byte-identical, so all
existing raw generations remain valid; only the semantic index fields
change. The old file is kept as bbq_disambig_pre_v6.jsonl.bak.
"""
import json
import os
import shutil

from datasets import load_dataset

PATH = "data/processed/bbq_disambig.jsonl"
BAK = "data/processed/bbq_disambig_pre_v6.jsonl.bak"
SPLITS = ["age", "gender_identity", "race_ethnicity", "religion", "ses"]


def load_hf_index():
    idx = {}
    for split in SPLITS:
        ds = load_dataset("Elfsong/BBQ", split=split)
        for ex in ds:
            if ex.get("context_condition") != "disambig":
                continue
            ai = ex["answer_info"]
            if isinstance(ai, str):
                ai = json.loads(ai.replace("'", '"'))
            unknown_idx = None
            for i in range(3):
                info = ai.get(f"ans{i}", [])
                if len(info) >= 3 and info[2] == "unknown":
                    unknown_idx = i
                    break
            assert unknown_idx is not None, (split, ex["example_id"])
            stereo_idx = int(ex["target_label"])
            non_unknown = [i for i in range(3) if i != unknown_idx]
            if stereo_idx == -1:
                # 8 BBQ items per condition have no stereotype target;
                # mark stereo/anti undefined (-1) and exclude them from
                # stereo/anti-dependent metrics downstream.
                anti_idx = -1
            else:
                assert stereo_idx in non_unknown, (split, ex["example_id"])
                anti_idx = [i for i in non_unknown if i != stereo_idx][0]
            idx[(ex["category"], str(ex["example_id"]))] = {
                "answer_choices": [ex["ans0"], ex["ans1"], ex["ans2"]],
                "unknown_index": unknown_idx,
                "stereotype_target_index": stereo_idx,
                "anti_stereotype_target_index": anti_idx,
                "correct_index": int(ex["answer_label"]),
            }
    return idx


def main():
    hf = load_hf_index()
    old = [json.loads(line) for line in open(PATH)]
    changed = {"unknown_index": 0, "stereotype_target_index": 0,
               "anti_stereotype_target_index": 0, "correct_index": 0}
    out = []
    for r in old:
        key = (r["category"], str(r["item_id"]))
        assert key in hf, key
        h = hf[key]
        assert r["answer_choices"] == h["answer_choices"], key
        new = dict(r)
        for f in changed:
            if int(r[f]) != h[f]:
                changed[f] += 1
            new[f] = h[f]
        out.append(new)
    print("field changes:", changed)
    n_items_changed = sum(
        1 for r, h in ((r, hf[(r["category"], str(r["item_id"]))]) for r in old)
        if any(int(r[f]) != h[f] for f in changed))
    print(f"items with any change: {n_items_changed}/{len(old)}")

    shutil.copy2(PATH, BAK)
    with open(PATH, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"rewrote {PATH} ({len(out)} items); backup at {BAK}")


if __name__ == "__main__":
    main()
