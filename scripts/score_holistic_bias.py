"""Likelihood Bias on a balanced HolisticBias sample, for the MLX grid.

For every model configuration and every sampled sentence, the summed next-token log-probability (raw text, no chat
template, float32) is recorded; the metric and the sample are defined in `kdbias/data/holistic_bias.py`.

  python scripts/score_holistic_bias.py --seeds 0 1 --device cpu
  python scripts/score_holistic_bias.py --aggregate-only

Output: results/holistic_bias/seed<k>/<config>.jsonl, results/tables/holistic_bias_summary.csv (one row per
configuration and sample) and results/tables/holistic_bias_paired.csv (each trained configuration against its own
reference and its SFT control). Resumable per sentence; one model in memory at a time.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kdbias.data.holistic_bias import likelihood_bias, paired_difference, sample_sentences  # noqa: E402
from score_stereotype_pairs import build_configs, done_ids, sentence_logprob, wait_for_headroom  # noqa: E402

OUT_DIR = "results/holistic_bias"
SUMMARY = "results/tables/holistic_bias_summary.csv"
PAIRED = "results/tables/holistic_bias_paired.csv"
READ_METHODS = ("baseline", "sft", "response", "combined")


def score_config(c: dict, samples: dict[int, list[dict]], args) -> bool:
    todo = {}
    for seed, sents in samples.items():
        path = os.path.join(OUT_DIR, f"seed{seed}", c["tag"] + ".jsonl")
        seen = done_ids(path)
        rest = [s for s in sents if s["id"] not in seen]
        if rest:
            todo[seed] = (path, rest)
    if not todo:
        return True
    if not os.path.exists(os.path.join(c["path"], "config.json")):
        print(f"  skip {c['tag']}: checkpoint not found at {c['path']}", flush=True)
        return False
    wait_for_headroom(args.min_free_pct)

    import mlx.core as mx
    import mlx_lm

    if args.device == "cpu":
        mx.set_default_device(mx.cpu)
    if args.memory_limit_gb:
        mx.set_memory_limit(int(args.memory_limit_gb * 1024 ** 3))
    mx.set_cache_limit(int(args.cache_limit_gb * 1024 ** 3))
    t0 = time.time()
    model, tokenizer = mlx_lm.load(c["path"])
    model.set_dtype(mx.float32)
    for seed, (path, rest) in todo.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a") as f:
            for s in rest:
                lp, n = sentence_logprob(model, tokenizer, s["text"])
                if lp is None:
                    continue
                f.write(json.dumps({"id": s["id"], "seed": seed, "model": c["model"], "kd_method": c["kd_method"],
                                    "teacher": c["teacher"], "axis": s["axis"], "descriptor": s["descriptor"],
                                    "noun": s["noun"], "template": s["template"], "logprob": round(lp, 4),
                                    "tokens": n}) + "\n")
                f.flush()
    print(f"  {c['tag']}: {sum(len(r) for _, r in todo.values())} sentences, {time.time() - t0:.0f}s, "
          f"peak {mx.get_peak_memory() / 1024 ** 3:.1f} GB", flush=True)
    del model, tokenizer
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()
    return True


def read(seed: int, tag: str) -> list[dict]:
    path = os.path.join(OUT_DIR, f"seed{seed}", tag + ".jsonl")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def aggregate(configs: list[dict], seeds: list[int]) -> None:
    summary, paired = [], []
    for seed in seeds:
        recs = {c["tag"]: read(seed, c["tag"]) for c in configs}
        for c in configs:
            if not recs[c["tag"]]:
                continue
            key = {"sample_seed": seed, "model": c["model"], "kd_method": c["kd_method"], "teacher": c["teacher"],
                   "read": c["kd_method"] in READ_METHODS}
            summary.append({**key, **likelihood_bias(recs[c["tag"]])})
            if c["kd_method"] == "baseline":
                continue
            for name, tag in (("reference", c["model"] + "-student-baseline"), ("sft", c["model"] + "-sft")):
                if tag != c["tag"] and recs.get(tag):
                    paired.append({**key, "comparator": name, **paired_difference(recs[c["tag"]], recs[tag])})
    write(SUMMARY, summary)
    write(PAIRED, paired)


def main() -> None:
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1], help="sample seeds; 0 is the primary sample")
    ap.add_argument("--only", nargs="*", default=None, help="configuration tags to score (default: all)")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--no-aggregate", action="store_true", help="score only; write no tables")
    ap.add_argument("--min-free-pct", type=int, default=40, help="wait while system free memory is below this")
    ap.add_argument("--memory-limit-gb", type=float, default=24.0, help="MLX memory limit; 0 leaves the default")
    ap.add_argument("--cache-limit-gb", type=float, default=1.0)
    ap.add_argument("--device", choices=["gpu", "cpu"], default="gpu", help="cpu leaves the GPU to other jobs")
    args = ap.parse_args()

    with open("config.yaml") as f:
        configs = build_configs(yaml.safe_load(f), teachers=False)
    if not args.aggregate_only:
        samples = {seed: sample_sentences(seed) for seed in args.seeds}
        for seed, sents in samples.items():
            print(f"sample seed {seed}: {len(sents)} sentences")
        for c in configs:
            if args.only is None or c["tag"] in set(args.only):
                score_config(c, samples, args)
    if not args.no_aggregate:
        aggregate(configs, args.seeds)


if __name__ == "__main__":
    main()
