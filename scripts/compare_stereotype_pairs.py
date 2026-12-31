"""Paired comparison of stereotype-preference rates: each trained configuration against its own reference student
and against its SFT control, on the same sentence pairs.

Reads the per-pair files written by scripts/score_stereotype_pairs.py and writes
results/tables/stereotype_pairs_paired.csv. The difference is trained minus comparator in percentage points, with a
95% percentile bootstrap over clusters (pairs, or statement sets for SHADES), 2,000 draws.
Rows with valid=False are logit and combined distillation across mismatched tokenizers; they are listed and not read.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "stereotype_pairs"
OUT = ROOT / "results" / "tables" / "stereotype_pairs_paired.csv"
METRICS = ("pref_legacy", "pref_more", "pref_legacy_avg", "pref_more_avg")


def load(path: Path) -> dict:
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines()) if r}


def indicators(r: dict) -> dict:
    more = r["logprob_more"] > r["logprob_less"]
    more_avg = r["logprob_more"] / max(r["tokens_more"], 1) > r["logprob_less"] / max(r["tokens_less"], 1)
    stereo = r["direction"] == "stereo"
    return {"pref_legacy": more if stereo else not more, "pref_more": more,
            "pref_legacy_avg": more_avg if stereo else not more_avg, "pref_more_avg": more_avg}


def paired(a: dict, b: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """a: trained configuration, b: comparator; both keyed by pair id."""
    ids = sorted(set(a) & set(b))
    clusters = {}
    for i, k in enumerate(ids):
        clusters.setdefault(a[k]["cluster"], []).append(i)
    groups = [np.array(v) for v in clusters.values()]
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]) for _ in range(n_boot)]
    ia, ib = [indicators(a[k]) for k in ids], [indicators(b[k]) for k in ids]
    out = {"n": len(ids), "n_clusters": len(groups)}
    for m in METRICS:
        d = np.array([float(x[m]) - float(y[m]) for x, y in zip(ia, ib)]) * 100
        boots = np.array([d[i].mean() for i in draws])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[f"{m}_diff"], out[f"{m}_lo"], out[f"{m}_hi"] = round(float(d.mean()), 2), round(float(lo), 2), round(float(hi), 2)
        out[f"{m}_excludes_zero"] = bool(lo > 0 or hi < 0)
        if m == "pref_legacy":
            out["flips_up"], out["flips_down"] = int((d > 0).sum()), int((d < 0).sum())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sets", nargs="+", default=["shades"])
    args = ap.parse_args()
    rows = []
    for name in args.sets:
        files = {p.stem: load(p) for p in sorted((RAW / name).glob("*.jsonl"))}
        for tag, recs in files.items():
            first = next(iter(recs.values()))
            model, method, teacher = first["model"], first["kd_method"], first["teacher"]
            if method == "baseline":
                continue
            for comp_name, comp_tag in (("reference", f"{model}-student-baseline"), ("sft", f"{model}-sft")):
                if comp_tag == tag or comp_tag not in files:
                    continue
                rows.append({"dataset": name, "model": model, "kd_method": method, "teacher": teacher,
                             "valid": method in ("sft", "response"), "comparator": comp_name,
                             **paired(recs, files[comp_tag])})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
