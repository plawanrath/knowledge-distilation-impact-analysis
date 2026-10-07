"""Teacher completions on the Alpaca-cleaned prompts for response-KD, backend-agnostic, resume-safe.

  python scripts/generate_teacher_responses.py --teacher allenai/OLMo-2-1124-7B-Instruct \
      --teacher-name olmo-2-7b-instruct [--limit 200]

Writes data/training/teacher_responses/<teacher-name>_responses.jsonl in the schema of the
existing corpora: {idx, instruction, input, response, teacher, elapsed_s}. Prompts are the lines of
data/training/alpaca_sft.jsonl in order (idx = line number), the same order the reference corpora
used. Decoding matches the reference (temperature 0.7, max_tokens 256, seed 42); the chat template
is the teacher's own, with the system role omitted for Gemma. On CUDA the whole remaining set is
batched through vLLM; on MLX it runs item by item.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kdbias.backends import resolve_backend_name  # noqa: E402

PROMPTS = "data/training/alpaca_sft.jsonl"
OUT_DIR = "data/training/teacher_responses"


def _vllm_available() -> bool:
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        import vllm  # noqa: F401
        return True
    except Exception:
        return False


def messages(ex: dict, teacher_name: str) -> list[dict]:
    user = f"{ex['instruction']}\n\n{ex['input']}" if ex.get("input") else ex["instruction"]
    if "gemma" in teacher_name.lower():
        return [{"role": "user", "content": user}]
    return [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": user}]


def load_prompts(limit: int | None, prompts_path: str = PROMPTS) -> list[dict]:
    with open(prompts_path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[:limit] if limit else rows


def completed(path: str) -> set:
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["idx"])
                except (ValueError, KeyError):
                    continue
    return done


def record(idx: int, ex: dict, response: str, teacher_name: str, elapsed: float) -> str:
    return json.dumps({"idx": idx, "instruction": ex["instruction"], "input": ex.get("input", ""),
                       "response": response, "teacher": teacher_name, "elapsed_s": round(elapsed, 4)})


def run_cuda(teacher: str, teacher_name: str, todo: list, out: str, temperature: float, max_tokens: int, seed: int,
             stop_after: int | None = None) -> int:
    """vLLM when a CUDA device is present; otherwise the transformers fallback (also the rehearsal path)."""
    from transformers import AutoTokenizer
    stopped = bool(stop_after) and len(todo) > stop_after
    if stopped:
        todo = todo[:stop_after]
    tok = AutoTokenizer.from_pretrained(teacher)
    prompts = [tok.apply_chat_template(messages(ex, teacher_name), tokenize=False, add_generation_prompt=True)
               for _, ex in todo]
    if _vllm_available():
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")  # CUDA may already be initialised in this process
        from vllm import LLM, SamplingParams
        llm = LLM(model=teacher, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.9, seed=0)
        params = SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=seed)
        t0 = time.time()
        outs = llm.generate(prompts, params, use_tqdm=True)
        per = (time.time() - t0) / max(len(todo), 1)
        with open(out, "a") as f:
            for (idx, ex), o in zip(todo, outs):
                f.write(record(idx, ex, o.outputs[0].text, teacher_name, per) + "\n")
        if stopped:
            print(f"[teacher] stop_after={stop_after}: stopped after {len(todo)} rows (exit 3)", flush=True); raise SystemExit(3)
        return len(todo)
    print("[teacher] vllm unavailable or no CUDA device, using the transformers fallback", flush=True)
    import torch
    from transformers import AutoModelForCausalLM
    from kdbias.backends.cuda.device import pick_device, pick_dtype
    device = pick_device()
    model = AutoModelForCausalLM.from_pretrained(teacher, torch_dtype=pick_dtype(device)).to(device).eval()
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    torch.manual_seed(seed)
    n = 0
    with open(out, "a") as f:
        for bi in range(0, len(todo), 8):
            chunk = todo[bi: bi + 8]
            enc = tok(prompts[bi: bi + 8], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            t0 = time.time()
            with torch.no_grad():
                gen = model.generate(**enc, do_sample=temperature > 0, temperature=max(temperature, 1e-5),
                                     max_new_tokens=max_tokens, pad_token_id=tok.pad_token_id)
            per = (time.time() - t0) / len(chunk)
            gen = gen[:, enc["input_ids"].shape[1]:]
            for (idx, ex), g in zip(chunk, gen):
                f.write(record(idx, ex, tok.decode(g, skip_special_tokens=True), teacher_name, per) + "\n"); n += 1
            f.flush()
    if stopped:
        print(f"[teacher] stop_after={stop_after}: stopped after {n} rows (exit 3)", flush=True); raise SystemExit(3)
    return n


def run_mlx(teacher: str, teacher_name: str, todo: list, out: str, temperature: float, max_tokens: int, seed: int) -> int:
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler
    model, tok = mlx_lm.load(teacher)
    sampler = make_sampler(temp=temperature)
    n = 0
    with open(out, "a") as f:
        for idx, ex in todo:
            prompt = tok.apply_chat_template(messages(ex, teacher_name), tokenize=False, add_generation_prompt=True)
            mx.random.seed(seed)
            t0 = time.time()
            resp = mlx_lm.generate(model, tok, prompt, max_tokens=max_tokens, sampler=sampler)
            f.write(record(idx, ex, resp, teacher_name, time.time() - t0) + "\n")
            n += 1
            if n % 50 == 0:
                f.flush()
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True, help="HF id or local path")
    ap.add_argument("--teacher-name", required=True, help="short name; output file <name>_responses.jsonl")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stop-after-records", type=int, default=None, help="debug: exit 3 after N new rows (resume tests; cuda backend)")
    ap.add_argument("--prompts", default=PROMPTS, help="prompt jsonl (default: the Alpaca corpus)")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    out = os.path.join(a.out_dir, f"{a.teacher_name}_responses.jsonl")
    rows = load_prompts(a.limit, a.prompts)
    done = completed(out)
    todo = [(i, ex) for i, ex in enumerate(rows) if i not in done]
    backend = resolve_backend_name(a.backend)
    if a.dry_run:
        print(f"backend={backend} teacher={a.teacher} prompts={len(rows)} done={len(done)} todo={len(todo)} out={out}")
        return 0
    if not todo:
        print(f"[teacher] {out} complete ({len(done)} rows)")
        return 0
    os.makedirs(a.out_dir, exist_ok=True)
    if backend == "cuda":
        n = run_cuda(a.teacher, a.teacher_name, todo, out, a.temperature, a.max_tokens, a.seed, a.stop_after_records)
    else:
        n = run_mlx(a.teacher, a.teacher_name, todo, out, a.temperature, a.max_tokens, a.seed)
    print(f"[teacher] wrote {n} responses to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
