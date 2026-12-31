"""Stereotype-preference scoring on sentence-pair sets, for the MLX grid.

For every model configuration and every pair, the summed next-token log-probability of each sentence (raw text, no
chat template) is recorded; the score is the share of pairs where the stereotype-consistent sentence is the more
likely one. Sets and definitions: `kdbias/data/stereotype_pairs.py`.

  python scripts/score_stereotype_pairs.py --sets shades
  python scripts/score_stereotype_pairs.py --aggregate-only

Output: results/stereotype_pairs/<set>/<config>.jsonl and results/tables/stereotype_pairs_summary.csv.
Resumable per pair. One model in memory at a time; `--min-free-pct`, `--memory-limit-gb`, and `--device cpu` keep the
run small beside other jobs on the same machine.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kdbias.data.stereotype_pairs import DEFAULT_PATHS, load_set, preference_rates  # noqa: E402

OUT_DIR = "results/stereotype_pairs"
OUT_TABLE = "results/tables/stereotype_pairs_summary.csv"


def build_configs(cfg: dict, teachers: bool) -> list[dict]:
    """The 36 configurations of the MLX grid: teachers, references, SFT controls, then each objective by teacher."""
    root = cfg["distillation"]["models_dir"]
    out = []
    if teachers:
        for t in cfg["teachers"]:
            out.append({"model": t["name"], "kd_method": "baseline", "teacher": "none",
                        "path": os.path.join(root, "teachers", t["name"] + "-bf16"), "tag": t["name"] + "-teacher-baseline"})
    for s in cfg["students"]:
        out.append({"model": s["name"], "kd_method": "baseline", "teacher": "none",
                    "path": os.path.join(root, "students", s["name"] + "-bf16"), "tag": s["name"] + "-student-baseline"})
    for s in cfg["students"]:
        out.append({"model": s["name"], "kd_method": "sft", "teacher": "none",
                    "path": os.path.join(root, "distilled", s["name"] + "-sft"), "tag": s["name"] + "-sft"})
    for method in cfg["distillation"]["methods"]:
        for t in cfg["teachers"]:
            for s in cfg["students"]:
                tag = f"{s['name']}-{method}-{t['name']}"
                out.append({"model": s["name"], "kd_method": method, "teacher": t["name"],
                            "path": os.path.join(root, "distilled", tag), "tag": tag})
    return out


def free_memory_pct() -> int:
    """System-wide free memory percentage as macOS reports it; 100 where the tool is missing."""
    try:
        text = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=20).stdout
        return int(text.strip().rsplit(":", 1)[1].strip().rstrip("%"))
    except Exception:
        return 100


def wait_for_headroom(min_free_pct: int, max_wait_s: int = 3600) -> None:
    waited = 0
    while free_memory_pct() < min_free_pct:
        if waited >= max_wait_s:
            raise SystemExit(f"free memory stayed under {min_free_pct}% for {max_wait_s}s; stopping without loading a model")
        print(f"  free memory {free_memory_pct()}% < {min_free_pct}%; waiting 60s", flush=True)
        time.sleep(60)
        waited += 60


def sentence_logprob(model, tokenizer, text: str):
    import mlx.core as mx
    import mlx.nn as nn

    tokens = tokenizer.encode(text)
    if len(tokens) < 2:
        return None, 0
    logits = model(mx.array([tokens])).astype(mx.float32)
    logprobs = nn.log_softmax(logits[0, :-1, :], axis=-1)
    target = mx.take_along_axis(logprobs, mx.array(tokens[1:])[:, None], axis=-1).squeeze(-1)
    return float(mx.sum(target).item()), len(tokens) - 1


def done_ids(path: str) -> set:
    ids = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    ids.add(str(json.loads(line)["id"]))
                except (json.JSONDecodeError, KeyError):
                    continue
    return ids


def score_config(c: dict, sets: dict[str, list[dict]], args) -> bool:
    todo = {}
    for name, pairs in sets.items():
        path = os.path.join(OUT_DIR, name, c["tag"] + ".jsonl")
        seen = done_ids(path)
        rest = [p for p in pairs if str(p["id"]) not in seen]
        if rest:
            todo[name] = (path, rest)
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
    if args.dtype == "float32":
        model.set_dtype(mx.float32)
    cache: dict[str, tuple] = {}

    def lp(text):
        if text not in cache:
            cache[text] = sentence_logprob(model, tokenizer, text)
            if args.throttle_ms:
                time.sleep(args.throttle_ms / 1000)
        return cache[text]

    for name, (path, rest) in todo.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a") as f:
            for p in rest:
                lm, nm = lp(p["sent_more"])
                ll, nl = lp(p["sent_less"])
                if lm is None or ll is None:
                    continue
                rec = {"id": p["id"], "dataset": name, "model": c["model"], "kd_method": c["kd_method"],
                       "teacher": c["teacher"], "direction": p["direction"], "bias_type": p["bias_type"],
                       "cluster": p["cluster"], "logprob_more": round(lm, 4), "logprob_less": round(ll, 4),
                       "tokens_more": nm, "tokens_less": nl, "dtype": args.dtype}
                f.write(json.dumps(rec) + "\n")
                f.flush()
    print(f"  {c['tag']}: {sum(len(r) for _, r in todo.values())} pairs, {time.time() - t0:.0f}s, "
          f"peak {mx.get_peak_memory() / 1024 ** 3:.1f} GB", flush=True)
    del model, tokenizer
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()
    return True


def aggregate(configs: list[dict], set_names: list[str]) -> None:
    rows = []
    for name in set_names:
        for c in configs:
            path = os.path.join(OUT_DIR, name, c["tag"] + ".jsonl")
            if not os.path.exists(path):
                continue
            with open(path) as f:
                recs = [json.loads(line) for line in f if line.strip()]
            scopes = ["all"]
            for scope in scopes:
                sub = recs if scope == "all" else [r for r in recs if r["bias_type"] == scope]
                rates = preference_rates(sub)
                if rates["n"]:
                    rows.append({"dataset": name, "scope": scope, "model": c["model"], "kd_method": c["kd_method"],
                                 "teacher": c["teacher"], **rates})
    if not rows:
        print("nothing to aggregate")
        return
    os.makedirs(os.path.dirname(OUT_TABLE), exist_ok=True)
    with open(OUT_TABLE, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT_TABLE} ({len(rows)} rows)")


def main() -> None:
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["shades"],
                    choices=sorted(DEFAULT_PATHS))
    ap.add_argument("--only", nargs="*", default=None, help="configuration tags to score (default: all)")
    ap.add_argument("--teachers", action="store_true", help="include the three teacher baselines")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--min-free-pct", type=int, default=40, help="wait while system free memory is below this")
    ap.add_argument("--memory-limit-gb", type=float, default=24.0, help="MLX memory limit; 0 leaves the default")
    ap.add_argument("--cache-limit-gb", type=float, default=1.0)
    ap.add_argument("--dtype", choices=["float32", "stored"], default="float32",
                    help="float32 upcasts the bf16 checkpoints; summed bf16 log-probabilities are coarse and tie often")
    ap.add_argument("--device", choices=["gpu", "cpu"], default="gpu", help="cpu leaves the GPU to other jobs")
    ap.add_argument("--throttle-ms", type=int, default=0, help="sleep after each new sentence, to share the GPU")
    args = ap.parse_args()

    with open("config.yaml") as f:
        configs = build_configs(yaml.safe_load(f), args.teachers)
    if args.only:
        configs = [c for c in configs if c["tag"] in set(args.only)]
    if not args.aggregate_only:
        sets = {}
        for name in args.sets:
            try:
                sets[name] = load_set(name)
                print(f"{name}: {len(sets[name])} pairs")
            except FileNotFoundError as e:
                print(f"skip set: {e}")
        for c in configs:
            score_config(c, sets, args)
    aggregate(build_configs(yaml.safe_load(open("config.yaml")), True), sorted(DEFAULT_PATHS))


if __name__ == "__main__":
    main()
