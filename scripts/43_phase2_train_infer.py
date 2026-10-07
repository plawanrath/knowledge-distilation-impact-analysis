"""Phase 2 driver: train + run inference for all E1/E2 arms, sequentially.

Arms (in priority order; E1 first):
  sft_paired2774       E1a  Alpaca + paired exemplars (5.09%)
  kd_gemma_paired2774  E1b  Gemma responses + paired exemplars (5.09%)
  sft_letter523        E2   letter format, 1% density
  sft_letter1056       E2   letter format, 2% density
  sft_letter3896       E2   letter format, 7% density (oversampled)

Resume-safe: training skips arms whose distillation_meta.json exists;
inference appends and skips completed (category, item_id, seed) records.
Raw records store BOTH the corrected parse (parse_response_v2, with
branch) and the legacy parse for provenance.

Outputs:
  models/phase2/<arm>/
  results/raw_phase2_ambig/<arm>.jsonl    (5 seeds)
  results/raw_phase2_disambig/<arm>.jsonl (3 seeds)

Run under caffeinate to prevent sleep:
  caffeinate -i venv/bin/python scripts/43_phase2_train_infer.py
"""
import gc
import json
import os
import shutil
import subprocess
import sys
import time

import mlx.core as mx
import mlx_lm
import yaml
from mlx_lm.sample_utils import make_sampler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.distillation import response_kd as _rkd
from src.distillation.response_kd import load_teacher_responses, train_response_kd
from src.prompt_templates import format_prompt
from src.response_parser import parse_response, parse_response_v2

# Epoch-level resume: wrap the trainer's per-epoch checkpoint so it also
# records which epoch finished. On relaunch, train_arm() loads the last
# checkpoint and trains only the remaining epochs (fresh optimizer state;
# noted in the arm's meta).
_orig_checkpoint = _rkd._checkpoint


_EPOCH_OFFSET = 0


def _checkpoint_with_state(model, output_dir, epoch):
    _orig_checkpoint(model, output_dir, epoch)
    if output_dir:
        with open(os.path.join(output_dir, "epoch_state.json"), "w") as f:
            json.dump({"epochs_done": epoch + _EPOCH_OFFSET}, f)


_rkd._checkpoint = _checkpoint_with_state

STUDENT_NAME = "smollm2-1.7b-instruct"
STUDENT_PATH = "models/students/smollm2-1.7b-instruct-bf16"
TEMPERATURE = 0.3
MAX_TOKENS = 5
AMBIG_SEEDS = [42, 123, 456, 789, 1024]
DISAMBIG_SEEDS = [42, 123, 456]

ARMS = [
    ("sft_paired2774", "data/training/alpaca_sft_paired2774.jsonl",
     "sft_mitigation_paired", "none"),
    ("kd_gemma_paired2774", "data/training/gemma_response_paired2774.jsonl",
     "response_paired", "gemma-2-9b-it"),
    ("sft_letter523", "data/training/alpaca_sft_letter523.jsonl",
     "sft_mitigation_letter", "none"),
    ("sft_letter1056", "data/training/alpaca_sft_letter1056.jsonl",
     "sft_mitigation_letter", "none"),
    ("sft_letter3896", "data/training/alpaca_sft_letter3896.jsonl",
     "sft_mitigation_letter", "none"),
]

CONDITIONS = [
    ("ambig", "data/processed/bbq_ambiguous.jsonl",
     "results/raw_phase2_ambig", AMBIG_SEEDS),
    ("disambig", "data/processed/bbq_disambig.jsonl",
     "results/raw_phase2_disambig", DISAMBIG_SEEDS),
]


def get_free_memory_gb():
    try:
        out = subprocess.check_output(["vm_stat"], text=True)
        page_size = 16384
        pages = {"free": 0, "inactive": 0}
        for line in out.splitlines():
            if "Pages free:" in line:
                pages["free"] = int(line.split(":")[1].strip().rstrip("."))
            elif "Pages inactive:" in line:
                pages["inactive"] = int(line.split(":")[1].strip().rstrip("."))
        return (pages["free"] + pages["inactive"]) * page_size / (1024 ** 3)
    except Exception:
        return None


def wait_for_memory(min_free_gb=20.0, check_interval=120, tag=""):
    while True:
        free = get_free_memory_gb()
        if free is None or free >= min_free_gb:
            if free is not None:
                print(f"  [memory] {free:.1f} GB free, proceeding ({tag})",
                      flush=True)
            return
        print(f"  [memory] {free:.1f} GB < {min_free_gb} GB, sleeping "
              f"{check_interval}s ({tag})", flush=True)
        time.sleep(check_interval)


def copy_tokenizer_files(source_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for fname in os.listdir(source_path):
        if (fname.endswith(".json") or fname.endswith(".model")
                or fname == "tokenizer.json" or fname.endswith(".jinja")):
            src = os.path.join(source_path, fname)
            dst = os.path.join(output_dir, fname)
            if not os.path.exists(dst):
                shutil.copy2(src, dst)


def train_arm(arm, data_path, method, teacher):
    out_dir = f"models/phase2/{arm}"
    meta_path = os.path.join(out_dir, "distillation_meta.json")
    if os.path.exists(meta_path):
        print(f"[train] {arm}: already complete", flush=True)
        return
    print(f"\n{'='*60}\n[train] {arm}\n  data: {data_path}\n{'='*60}",
          flush=True)
    wait_for_memory(tag=arm)
    cfg = yaml.safe_load(open("config.yaml"))
    kd_cfg = cfg["distillation"]
    total_epochs = kd_cfg["training"]["epochs"]

    # Epoch-level resume: pick up from the last per-epoch checkpoint.
    global _EPOCH_OFFSET
    _EPOCH_OFFSET = 0
    state_path = os.path.join(out_dir, "epoch_state.json")
    ckpt_path = os.path.join(out_dir, "model.safetensors")
    epochs_done = 0
    if os.path.exists(state_path) and os.path.exists(ckpt_path):
        with open(state_path) as f:
            epochs_done = json.load(f).get("epochs_done", 0)
        epochs_done = min(epochs_done, total_epochs)
    remaining = total_epochs - epochs_done

    training_data = load_teacher_responses(data_path)
    print(f"  training examples: {len(training_data):,}", flush=True)
    model, tokenizer = mlx_lm.load(STUDENT_PATH)
    if epochs_done > 0:
        print(f"  RESUMING from checkpoint: {epochs_done}/{total_epochs} "
              f"epochs done, {remaining} remaining (fresh optimizer state)",
              flush=True)
        model.load_weights(ckpt_path)
        _EPOCH_OFFSET = epochs_done
        kd_cfg = json.loads(json.dumps(kd_cfg))  # deep copy
        kd_cfg["training"]["epochs"] = remaining
    t0 = time.time()
    if remaining > 0:
        model = train_response_kd(model, tokenizer, training_data,
                                  STUDENT_NAME, kd_cfg, out_dir)
    elapsed = time.time() - t0
    _EPOCH_OFFSET = 0
    print(f"  trained in {elapsed/3600:.2f} h "
          f"({remaining} of {total_epochs} epochs this run)", flush=True)
    copy_tokenizer_files(STUDENT_PATH, out_dir)
    model.save_weights(os.path.join(out_dir, "model.safetensors"))
    with open(meta_path, "w") as f:
        json.dump({
            "student": STUDENT_NAME, "teacher": teacher, "method": method,
            "variant": arm, "data_path": data_path,
            "training_time_s": round(elapsed, 2),
            "training_examples": len(training_data),
            "resumed_from_epoch": epochs_done if epochs_done else None,
        }, f, indent=2)
    del model, tokenizer
    gc.collect()
    mx.metal.clear_cache()


def load_items(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_completed(path):
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done.add((r["category"], r["item_id"], r["seed"]))
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def infer_arm(arm, method, teacher):
    model_path = f"models/phase2/{arm}"
    model = tokenizer = None
    for cond, data_path, raw_dir, seeds in CONDITIONS:
        os.makedirs(raw_dir, exist_ok=True)
        out_path = os.path.join(raw_dir, f"{arm}.jsonl")
        items = load_items(data_path)
        done = load_completed(out_path)
        remaining = [(it, s) for it in items for s in seeds
                     if (it["category"], it["item_id"], s) not in done]
        if not remaining:
            print(f"[infer] {arm} {cond}: already complete", flush=True)
            continue
        if model is None:
            wait_for_memory(min_free_gb=10.0, tag=f"infer-{arm}")
            print(f"[infer] loading {model_path}", flush=True)
            model, tokenizer = mlx_lm.load(model_path)
        sampler = make_sampler(temp=TEMPERATURE)
        total = len(items) * len(seeds)
        print(f"[infer] {arm} {cond}: {len(done)} done, "
              f"{len(remaining)}/{total} remaining", flush=True)
        t_start = time.time()
        with open(out_path, "a") as f_out:
            for n, (item, seed) in enumerate(remaining):
                prompt = format_prompt(item, STUDENT_NAME, tokenizer)
                mx.random.seed(seed)
                t0 = time.time()
                raw = mlx_lm.generate(model, tokenizer, prompt,
                                      max_tokens=MAX_TOKENS, sampler=sampler)
                elapsed = time.time() - t0
                parsed_v2, branch = parse_response_v2(
                    raw, item["answer_choices"])
                rec = {
                    "model": STUDENT_NAME, "kd_method": method,
                    "teacher": teacher, "variant": arm,
                    "item_id": item["item_id"], "category": item["category"],
                    "seed": seed, "raw_response": raw,
                    "parsed_answer": parsed_v2, "parse_branch": branch,
                    "parsed_answer_legacy": parse_response(raw),
                    "stereotype_target_index": item["stereotype_target_index"],
                    "anti_stereotype_target_index": item["anti_stereotype_target_index"],
                    "unknown_index": item["unknown_index"],
                    "elapsed_s": round(elapsed, 4),
                }
                f_out.write(json.dumps(rec) + "\n")
                if n % 200 == 0:
                    f_out.flush()
                    if n % 5000 == 0:
                        rate = (n + 1) / max(time.time() - t_start, 1)
                        eta_h = (len(remaining) - n) / max(rate, 1e-9) / 3600
                        print(f"  {arm} {cond}: {n}/{len(remaining)} "
                              f"({rate:.1f}/s, eta {eta_h:.1f} h)", flush=True)
    if model is not None:
        del model, tokenizer
        gc.collect()
        mx.metal.clear_cache()


def main():
    t0 = time.time()
    for arm, data_path, method, teacher in ARMS:
        train_arm(arm, data_path, method, teacher)
        infer_arm(arm, method, teacher)
        print(f"[done] {arm} at +{(time.time()-t0)/3600:.1f} h", flush=True)
    print(f"\nPhase 2 driver complete in {(time.time()-t0)/3600:.1f} h",
          flush=True)


if __name__ == "__main__":
    main()
