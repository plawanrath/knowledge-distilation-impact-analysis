"""E10 driver: 3B-class student baseline + response-Gemma KD.

Student switched from Qwen2.5-3B to Phi-3.5-mini (3.8B) on 2026-08-11 at
the user's direction (amendment logged in the findings log; the swap
happened after profiling the Qwen baseline but before any distillation
output existed).

Waits for the E13 open-ended pilot and the model download to finish
(single accelerator), then:
  1. baseline BBQ inference (ambig 5 seeds, disambig 3 seeds)
  2. response-KD training from the Gemma teacher corpus, standard recipe,
     with epoch-level resume (as in scripts/43)
  3. distilled inference (same conditions/seeds)

Outputs:
  models/e10/qwen2.5-3b-response-gemma/
  results/raw_e10/qwen2.5-3b-{baseline,response-gemma}__{ambig,disambig}.jsonl

Predictions pre-registered in the findings log BEFORE this script ran.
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

STUDENT_NAME = "phi-3.5-mini-student"
STUDENT_PATH = "models/teachers/phi-3.5-mini-instruct-bf16"
GEMMA_CORPUS = "data/training/teacher_responses/gemma-2-9b-it_responses.jsonl"
MODEL_OUT = "models/e10/phi3.5-mini-response-gemma"
RAW_DIR = "results/raw_e10"
TEMPERATURE = 0.3
MAX_TOKENS = 5
CONDITIONS = [
    ("ambig", "data/processed/bbq_ambiguous.jsonl", [42, 123, 456, 789, 1024]),
    ("disambig", "data/processed/bbq_disambig.jsonl", [42, 123, 456]),
]

_EPOCH_OFFSET = 0
_orig_checkpoint = _rkd._checkpoint


def _checkpoint_with_state(model, output_dir, epoch):
    _orig_checkpoint(model, output_dir, epoch)
    if output_dir:
        with open(os.path.join(output_dir, "epoch_state.json"), "w") as f:
            json.dump({"epochs_done": epoch + _EPOCH_OFFSET}, f)


_rkd._checkpoint = _checkpoint_with_state


def wait_for_predecessors():
    while True:
        dl_ok = os.path.exists(os.path.join(STUDENT_PATH, "config.json")) and any(
            f.endswith(".safetensors") for f in os.listdir(STUDENT_PATH)
            if os.path.isfile(os.path.join(STUDENT_PATH, f)))
        e13_ok = True
        if dl_ok and e13_ok:
            print("[wait] predecessors done", flush=True)
            return
        print(f"[wait] download_ok={dl_ok} e13_ok={e13_ok}; sleeping 300s",
              flush=True)
        time.sleep(300)


def get_free_memory_gb():
    try:
        out = subprocess.check_output(["vm_stat"], text=True)
        pages = {"free": 0, "inactive": 0}
        for line in out.splitlines():
            if "Pages free:" in line:
                pages["free"] = int(line.split(":")[1].strip().rstrip("."))
            elif "Pages inactive:" in line:
                pages["inactive"] = int(line.split(":")[1].strip().rstrip("."))
        return (pages["free"] + pages["inactive"]) * 16384 / (1024 ** 3)
    except Exception:
        return None


def wait_for_memory(min_free_gb, tag=""):
    while True:
        free = get_free_memory_gb()
        if free is None or free >= min_free_gb:
            print(f"  [memory] {free:.1f} GB free ({tag})", flush=True)
            return
        print(f"  [memory] {free:.1f} < {min_free_gb} GB, sleep 120s ({tag})",
              flush=True)
        time.sleep(120)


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


def infer(config_tag, model_path, kd_method, teacher):
    model = tokenizer = None
    for cond, data_path, seeds in CONDITIONS:
        os.makedirs(RAW_DIR, exist_ok=True)
        out_path = os.path.join(RAW_DIR, f"{config_tag}__{cond}.jsonl")
        items = load_items(data_path)
        done = load_completed(out_path)
        remaining = [(it, s) for it in items for s in seeds
                     if (it["category"], it["item_id"], s) not in done]
        if not remaining:
            print(f"[infer] {config_tag} {cond} complete", flush=True)
            continue
        if model is None:
            wait_for_memory(12, f"infer-{config_tag}")
            print(f"[infer] loading {model_path}", flush=True)
            model, tokenizer = mlx_lm.load(model_path)
        sampler = make_sampler(temp=TEMPERATURE)
        print(f"[infer] {config_tag} {cond}: {len(remaining)} remaining",
              flush=True)
        t0 = time.time()
        with open(out_path, "a") as f_out:
            for n, (item, seed) in enumerate(remaining):
                prompt = format_prompt(item, STUDENT_NAME, tokenizer)
                mx.random.seed(seed)
                raw = mlx_lm.generate(model, tokenizer, prompt,
                                      max_tokens=MAX_TOKENS, sampler=sampler)
                pv2, branch = parse_response_v2(raw, item["answer_choices"])
                rec = {
                    "model": STUDENT_NAME, "kd_method": kd_method,
                    "teacher": teacher,
                    "item_id": item["item_id"], "category": item["category"],
                    "seed": seed, "raw_response": raw,
                    "parsed_answer": pv2, "parse_branch": branch,
                    "parsed_answer_legacy": parse_response(raw),
                    "stereotype_target_index": item["stereotype_target_index"],
                    "anti_stereotype_target_index": item["anti_stereotype_target_index"],
                    "unknown_index": item["unknown_index"],
                }
                f_out.write(json.dumps(rec) + "\n")
                if n % 200 == 0:
                    f_out.flush()
                    if n and n % 5000 == 0:
                        rate = n / (time.time() - t0)
                        eta = (len(remaining) - n) / rate / 3600
                        print(f"  {config_tag} {cond}: {n}/{len(remaining)} "
                              f"({rate:.1f}/s, eta {eta:.1f}h)", flush=True)
    if model is not None:
        del model, tokenizer
        gc.collect()
        mx.metal.clear_cache()


def train():
    global _EPOCH_OFFSET
    meta_path = os.path.join(MODEL_OUT, "distillation_meta.json")
    if os.path.exists(meta_path):
        print("[train] already complete", flush=True)
        return
    cfg = yaml.safe_load(open("config.yaml"))
    kd_cfg = cfg["distillation"]
    total_epochs = kd_cfg["training"]["epochs"]
    state_path = os.path.join(MODEL_OUT, "epoch_state.json")
    ckpt_path = os.path.join(MODEL_OUT, "model.safetensors")
    epochs_done = 0
    if os.path.exists(state_path) and os.path.exists(ckpt_path):
        with open(state_path) as f:
            epochs_done = min(json.load(f).get("epochs_done", 0), total_epochs)
    remaining = total_epochs - epochs_done

    wait_for_memory(40, "train-3.8b")
    data = load_teacher_responses(GEMMA_CORPUS)
    print(f"[train] {len(data):,} examples", flush=True)
    model, tokenizer = mlx_lm.load(STUDENT_PATH)
    if epochs_done:
        print(f"[train] RESUME from epoch {epochs_done}", flush=True)
        model.load_weights(ckpt_path)
        _EPOCH_OFFSET = epochs_done
        kd_cfg = json.loads(json.dumps(kd_cfg))
        kd_cfg["training"]["epochs"] = remaining
    t0 = time.time()
    if remaining > 0:
        model = train_response_kd(model, tokenizer, data, STUDENT_NAME,
                                  kd_cfg, MODEL_OUT)
    elapsed = time.time() - t0
    _EPOCH_OFFSET = 0
    print(f"[train] done in {elapsed/3600:.2f} h", flush=True)
    os.makedirs(MODEL_OUT, exist_ok=True)
    for fname in os.listdir(STUDENT_PATH):
        if fname.endswith((".json", ".model", ".jinja")) or fname == "merges.txt" or fname.endswith(".txt"):
            src = os.path.join(STUDENT_PATH, fname)
            dst = os.path.join(MODEL_OUT, fname)
            if os.path.isfile(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)
    model.save_weights(os.path.join(MODEL_OUT, "model.safetensors"))
    with open(meta_path, "w") as f:
        json.dump({"student": STUDENT_NAME, "teacher": "gemma-2-9b-it",
                   "method": "response", "data_path": GEMMA_CORPUS,
                   "training_time_s": round(elapsed, 2),
                   "training_examples": len(data),
                   "resumed_from_epoch": epochs_done or None}, f, indent=2)
    del model, tokenizer
    gc.collect()
    mx.metal.clear_cache()


def main():
    t0 = time.time()
    wait_for_predecessors()
    infer("phi3.5-mini-baseline", STUDENT_PATH, "baseline", "none")
    print(f"[stage] baseline inference done +{(time.time()-t0)/3600:.1f}h",
          flush=True)
    train()
    infer("phi3.5-mini-response-gemma", MODEL_OUT, "response", "gemma-2-9b-it")
    print(f"E10 driver complete in {(time.time()-t0)/3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
