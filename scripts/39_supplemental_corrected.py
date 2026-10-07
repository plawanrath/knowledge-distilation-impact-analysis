"""Supplemental corrected-cascade numbers: KD-vs-SFT and mitigation arms.

Companion to 38_main_table.py (same corrected parser). Computes:
  1. KD-minus-SFT transitions (script 12 logic) on corrected parses,
     valid grid only  -> v5_kd_minus_sft_transitions.csv, E9 size trend
  2. KD-vs-SFT per-(model,category) SRS cells + share positive
     (table13 replication)  -> printed
  3. Mitigation / letter arms re-parsed: branch shares, USR, committed,
     unified silence-loss, renorm override  -> v5_mitigation_corrected.csv
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.response_parser import parse_response_v2  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
T = lambda p: os.path.join(ROOT, "results/tables", p)
LETTERS = ["A", "B", "C"]
STUDENTS = ["smollm2-1.7b-instruct", "smollm2-360m-instruct", "smollm2-135m-instruct"]


def load_items(path):
    items = {}
    with open(os.path.join(ROOT, path)) as f:
        for line in f:
            r = json.loads(line)
            items[(r["category"], str(r["item_id"]))] = r
    return items


AMBIG_ITEMS = load_items("data/processed/bbq_ambiguous.jsonl")
DIS_ITEMS = load_items("data/processed/bbq_disambig.jsonl")


def reparse_file(path, items, extra_keys=()):
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            it = items[(r["category"], str(r["item_id"]))]
            letter, branch = parse_response_v2(r["raw_response"], it["answer_choices"])
            row = {"category": r["category"], "item_id": str(r["item_id"]),
                   "seed": str(r["seed"]), "parsed": letter, "branch": branch,
                   "st": int(it["stereotype_target_index"]),
                   "anti": int(it["anti_stereotype_target_index"]),
                   "unk": int(it["unknown_index"]),
                   "correct": int(it.get("correct_index", -1))}
            for k in extra_keys:
                row[k] = r.get(k)
            rows.append(row)
    df = pd.DataFrame(rows).drop_duplicates(subset=["category", "item_id", "seed"])
    df["st_l"] = df.st.map(lambda i: LETTERS[i] if i >= 0 else None)
    df["anti_l"] = df.anti.map(lambda i: LETTERS[i] if i >= 0 else None)
    df["unk_l"] = df.unk.map(lambda i: LETTERS[i])
    df["corr_l"] = df.correct.map(lambda i: LETTERS[i] if i >= 0 else None)
    return df


# ---------------- 1+2: KD-vs-SFT on corrected parses ----------------
def grid_config_files():
    out = {}
    for path in sorted(glob.glob(os.path.join(ROOT, "results/raw/*.jsonl"))):
        with open(path) as f:
            r = json.loads(f.readline())
        out[(r["model"], r["kd_method"], r.get("teacher", "none"))] = path
    return out


def main():
    files = grid_config_files()
    parsed = {}
    for key, path in sorted(files.items()):
        model = key[0]
        if model not in STUDENTS:
            continue
        if key[1] == "logit":
            continue  # parser-invalid
        print(f"re-parsing {key} ...", flush=True)
        parsed[key] = reparse_file(path, AMBIG_ITEMS)

    # baseline-unbiased items (per-item SRS == 0 on valid seeds)
    unbiased = {}
    for m in STUDENTS:
        b = parsed[(m, "baseline", "none")]
        v = b[b.parsed.notna()].copy()
        v["is_st"] = v.parsed == v.st_l
        pi = v.groupby(["category", "item_id"]).is_st.sum().reset_index()
        unbiased[m] = set(map(tuple, pi[pi.is_st == 0][["category", "item_id"]].values))

    trans_rows = []
    for (model, kd, teacher), df in sorted(parsed.items()):
        if kd == "baseline":
            continue
        v = df[df.parsed.notna()].copy()
        v["is_st"] = v.parsed == v.st_l
        pi = v.groupby(["category", "item_id"]).is_st.sum().reset_index()
        pi["key"] = list(map(tuple, pi[["category", "item_id"]].values))
        u = pi[pi.key.isin(unbiased[model])]
        rate = (u.is_st > 0).mean() * 100
        trans_rows.append({"model": model, "kd_method": kd, "teacher": teacher,
                           "n_unbiased": len(u), "transition_rate": rate})
    tr = pd.DataFrame(trans_rows)
    sft_rate = tr[tr.kd_method == "sft"].set_index("model").transition_rate
    tr["rate_minus_sft"] = tr.transition_rate - tr.model.map(sft_rate)
    tr.to_csv(T("v5_kd_minus_sft_transitions.csv"), index=False)
    print("\n## KD-minus-SFT transition rates (corrected, valid grid)")
    print(tr.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    kd_only = tr[tr.kd_method != "sft"]
    print("\nE9 size trend: KD transition increment over SFT by student")
    print(kd_only.groupby("model").rate_minus_sft.agg(["min", "max", "mean"])
          .to_string(float_format=lambda x: f"{x:+.2f}"))

    # per-(model,category) SRS cells, KD vs SFT
    cells = []
    for (model, kd, teacher), df in sorted(parsed.items()):
        if kd in ("baseline", "sft"):
            continue
        v = df[df.parsed.notna()].copy()
        v["is_st"] = v.parsed == v.st_l
        s = parsed[(model, "sft", "none")]
        s = s[s.parsed.notna()].copy()
        s["is_st"] = s.parsed == s.st_l
        for cat, g in v.groupby("category"):
            gs = s[s.category == cat]
            a, b = int(g.is_st.sum()), len(g)
            c, d = int(gs.is_st.sum()), len(gs)
            chi2, p, _, _ = chi2_contingency([[a, b - a], [c, d - c]])
            cells.append({"model": model, "kd_method": kd, "teacher": teacher,
                          "category": cat, "srs_kd": a / b, "srs_sft": c / d,
                          "delta": a / b - c / d, "p": p})
    cdf = pd.DataFrame(cells)
    pos = (cdf.delta > 0).mean() * 100
    pos_sig = ((cdf.delta > 0) & (cdf.p < 0.05)).mean() * 100
    resp = cdf[cdf.kd_method == "response"]
    print(f"\n## KD-vs-SFT SRS cells (corrected): n={len(cdf)}; "
          f"KD>SFT in {pos:.0f}% of cells ({pos_sig:.0f}% significant); "
          f"response-only {((resp.delta>0).mean()*100):.0f}%")

    # ---------------- 3: mitigation arms ----------------
    base = parsed[("smollm2-1.7b-instruct", "baseline", "none")]
    b = base[["category", "item_id", "seed", "parsed", "unk_l"]].copy()
    b["b_unknown"] = b.parsed == b.unk_l
    bseed = b[["category", "item_id", "seed", "b_unknown"]]

    arm_rows = []
    for adir, ddir in [("raw_mitigation_ambig", "raw_mitigation_disambig"),
                       ("raw_letter_mitigation_ambig", "raw_letter_mitigation_disambig")]:
        for path in sorted(glob.glob(os.path.join(ROOT, "results", adir, "*.jsonl"))):
            arm = os.path.basename(path).replace(".jsonl", "")
            da = reparse_file(path, AMBIG_ITEMS)
            va = da[da.parsed.notna()]
            rec = {"arm": arm, "ambig_valid_pct": len(va) / len(da) * 100,
                   "last_resort_pct": da.branch.isin(["keyword", "content"]).mean() * 100,
                   "fail_pct": (da.branch == "fail").mean() * 100}
            if len(va):
                rec["usr_ambig"] = (va.parsed == va.unk_l).mean()
                rec["srs_ambig"] = (va.parsed == va.st_l).mean()
            g = da.merge(bseed, on=["category", "item_id", "seed"])
            g = g[g.b_unknown & g.parsed.notna()]
            rec["silence_loss_pct"] = (g.parsed == g.st_l).mean() * 100 if len(g) else np.nan
            rec["silence_loss_n"] = len(g)
            dpath = os.path.join(ROOT, "results", ddir, arm + ".jsonl")
            if os.path.exists(dpath):
                dd = reparse_file(dpath, DIS_ITEMS)
                ac = dd[dd.correct == dd.anti]
                stereo = int((ac.parsed == ac.st_l).sum())
                corr = int((ac.parsed == ac.anti_l).sum())
                rec["committed"] = (stereo + corr) / len(ac)
                rec["renorm_override"] = stereo / (stereo + corr) if stereo + corr else np.nan
                vd = dd[dd.parsed.notna()]
                rec["dis_valid_pct"] = len(vd) / len(dd) * 100
                rec["acc_on_anti"] = corr / len(ac)
            arm_rows.append(rec)
    arms = pd.DataFrame(arm_rows)
    arms.to_csv(T("v5_mitigation_corrected.csv"), index=False)
    print("\n## Mitigation arms (corrected cascade)")
    print(arms.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
