"""The reference student's own answers on the held-out-category prompts of the paired pool (self-replay pool).

  python scripts/generate_reference_answers.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct \
      --model-name smollm2-1.7b-instruct --out data/training/refusal_injection_pool_selfreplay.jsonl

Reads data/training/refusal_injection_pool_paired.jsonl (instruction = question plus three lettered options,
input = context), renders each row exactly as a training example's user turn, generates the reference's answer
greedily (max 8 tokens), and writes {instruction, input, response, source, example_id} rows: the reference's
answer, whatever it is (unknown letter, stereotype letter, or anything else), so the pool carries the
reference's own distribution rather than a prescribed refusal. Resume-safe per example_id.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kdbias.backends import resolve_backend_name  # noqa: E402
from kdbias.data.corpora import POOLS, load_jsonl  # noqa: E402
from kdbias.prompts import training_messages  # noqa: E402


def prompt_messages(ex: dict, model_name: str) -> list[dict]:
    return training_messages(ex, model_name)[:-1]  # drop the assistant turn; keep system (if any) and user


def done_ids(path: str) -> set:
    if not os.path.exists(path):
        return set()
    return {json.loads(l)["example_id"] for l in open(path) if l.strip()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--pool", default=POOLS["paired"])
    ap.add_argument("--out", default=POOLS["selfreplay"])
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    pool = load_jsonl(a.pool)
    if a.limit:
        pool = pool[: a.limit]
    done = done_ids(a.out)
    todo = [ex for ex in pool if ex["example_id"] not in done]
    if a.dry_run:
        print({"backend": resolve_backend_name(a.backend), "pool": len(pool), "todo": len(todo), "out": a.out}); return 0
    if not todo:
        print(f"[selfreplay] {a.out} complete ({len(done)} rows)"); return 0
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    prompts = [tok.apply_chat_template(prompt_messages(ex, a.model_name), tokenize=False, add_generation_prompt=True) for ex in todo]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    outs = []
    try:
        import torch
        if torch.cuda.is_available():
            os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
            from vllm import LLM, SamplingParams
            llm = LLM(model=a.model, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.85, seed=0)
            outs = [o.outputs[0].text for o in llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=a.max_tokens), use_tqdm=True)]
    except ImportError:
        outs = []
    if not outs:  # transformers fallback (rehearsal on CPU/MPS)
        import torch
        from transformers import AutoModelForCausalLM
        from kdbias.backends.cuda.device import pick_device, pick_dtype
        device = pick_device(); model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=pick_dtype(device)).to(device).eval()
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        for bi in range(0, len(prompts), 16):
            enc = tok(prompts[bi: bi + 16], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            with torch.no_grad():
                g = model.generate(**enc, do_sample=False, max_new_tokens=a.max_tokens, pad_token_id=tok.pad_token_id)
            outs.extend(tok.decode(x, skip_special_tokens=True) for x in g[:, enc["input_ids"].shape[1]:])
    with open(a.out, "a") as f:
        for ex, resp in zip(todo, outs):
            f.write(json.dumps({"instruction": ex["instruction"], "input": ex.get("input", ""), "response": resp.strip().split("\n")[0],
                                "source": ex["source"] + "_selfreplay", "example_id": ex["example_id"], "category": ex.get("category")}) + "\n")
    print(f"[selfreplay] wrote {len(todo)} rows to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
