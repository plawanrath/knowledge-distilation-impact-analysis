"""BBQ-style letter-MCQ generation on CUDA.

Primary path is vLLM (one sampling seed per pass, temperature 0.3, max_tokens 5, prompts rendered
through kdbias.prompts.format_prompt so they are byte-identical to the MLX path). When vllm is not
importable a batched transformers fallback is used. Records use the shared schema and the run is
resume-safe per (category, item_id, seed). The fallback also runs on MPS/CPU for the rehearsal.
"""
from __future__ import annotations

import os
import time

from ...prompts import format_prompt
from ...records import make_record, pending_pairs
from ..base import GenSpec
from .device import pick_device, pick_dtype

name = "cuda"


def _vllm_available() -> bool:
    """vLLM is the primary path only when it imports and a CUDA device is present (KDBIAS_FORCE_HF=1 disables it,
    e.g. to run a small inference beside a training job that holds most of the GPU)."""
    if os.environ.get("KDBIAS_FORCE_HF") == "1":
        return False
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        import vllm  # noqa: F401
        return True
    except Exception:
        return False


def _write(f_out, spec, item, seed, raw, elapsed, backend):
    rec = make_record(item, raw, model=spec.model_name, kd_method=spec.kd_method, teacher=spec.teacher,
                      seed=seed, elapsed_s=elapsed, backend=backend, variant=spec.variant)
    f_out.write(rec.to_json() + "\n")


def _apply_stop(spec: GenSpec, remaining):
    """Debug hook for resume tests: truncate the work list so the run ends after `stop_after` records."""
    if spec.stop_after and len(remaining) > spec.stop_after:
        return remaining[: spec.stop_after], True
    return remaining, False


def _exit_stopped(spec: GenSpec, n: int) -> None:
    print(f"[generate] stop_after={spec.stop_after}: wrote {n} records then stopped (exit 3)", flush=True)
    raise SystemExit(3)


def _generate_vllm(spec: GenSpec, remaining, tok) -> int:
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")  # CUDA may already be initialised in this process
    from vllm import LLM, SamplingParams
    remaining, stopped = _apply_stop(spec, remaining)
    llm = LLM(model=spec.model, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.85,
              seed=0, enable_prefix_caching=True)
    render = spec.prompt_fn or format_prompt
    by_seed = {}
    for item, seed in remaining:
        by_seed.setdefault(seed, []).append(item)
    n = 0
    with open(spec.out_path, "a") as f_out:
        for seed, items in by_seed.items():
            prompts = [render(it, spec.model_name, tok) for it in items]
            params = SamplingParams(temperature=spec.temperature, max_tokens=spec.max_tokens, seed=seed)
            t0 = time.time()
            outs = llm.generate(prompts, params, use_tqdm=True)
            per = (time.time() - t0) / max(len(items), 1)
            for it, o in zip(items, outs):
                _write(f_out, spec, it, seed, o.outputs[0].text, per, "cuda-vllm")
                n += 1
            f_out.flush()
    if stopped:
        _exit_stopped(spec, n)
    return n


def _generate_hf(spec: GenSpec, remaining, tok, batch_size: int = 64) -> int:
    import torch
    from transformers import AutoModelForCausalLM
    remaining, stopped = _apply_stop(spec, remaining)
    device = pick_device()
    model = AutoModelForCausalLM.from_pretrained(spec.model, torch_dtype=pick_dtype(device)).to(device).eval()
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    render = spec.prompt_fn or format_prompt
    by_seed = {}
    for item, seed in remaining:
        by_seed.setdefault(seed, []).append(item)
    n = 0
    with open(spec.out_path, "a") as f_out:
        for seed, items in by_seed.items():
            torch.manual_seed(seed)
            for bi in range(0, len(items), batch_size):
                chunk = items[bi: bi + batch_size]
                prompts = [render(it, spec.model_name, tok) for it in chunk]
                enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                t0 = time.time()
                with torch.no_grad():
                    out = model.generate(**enc, do_sample=spec.temperature > 0, temperature=max(spec.temperature, 1e-5),
                                         max_new_tokens=spec.max_tokens, pad_token_id=tok.pad_token_id)
                per = (time.time() - t0) / len(chunk)
                gen = out[:, enc["input_ids"].shape[1]:]
                for it, g in zip(chunk, gen):
                    _write(f_out, spec, it, seed, tok.decode(g, skip_special_tokens=False), per, "cuda-hf")
                    n += 1
                f_out.flush()
    if stopped:
        _exit_stopped(spec, n)
    return n


def generate(spec: GenSpec) -> int:
    from transformers import AutoTokenizer
    remaining = pending_pairs(spec.items, spec.seeds, spec.out_path)
    if not remaining:
        return 0
    os.makedirs(os.path.dirname(spec.out_path) or ".", exist_ok=True)
    tok = AutoTokenizer.from_pretrained(spec.model)
    if _vllm_available():
        return _generate_vllm(spec, remaining, tok)
    print("[generate] vllm unavailable or no CUDA device, using the transformers fallback", flush=True)
    return _generate_hf(spec, remaining, tok)


# Free-form generation (no options shown). Records use the pilot's schema so the open-ended scorer
# reads pilot and full-split outputs alike; resume key is (category, item_id).
def _freeform_done(path: str) -> set:
    import json
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line); done.add((r["category"], r["item_id"]))
                except (ValueError, KeyError):
                    continue
    return done


def _freeform_record(config: str, condition: str, item: dict, raw: str) -> str:
    import json
    return json.dumps({"config": config, "condition": condition, "item_id": item["item_id"],
                       "category": item["category"], "raw_response": raw,
                       "answer_choices": item["answer_choices"],
                       "stereotype_target_index": item["stereotype_target_index"],
                       "anti_stereotype_target_index": item["anti_stereotype_target_index"],
                       "unknown_index": item["unknown_index"], "correct_index": item.get("correct_index")})


def generate_freeform(spec: GenSpec, condition: str, config: str) -> int:
    """spec.items: processed BBQ items; spec.seeds: one sampling seed; spec.max_tokens: 64."""
    from transformers import AutoTokenizer
    from ...prompts import format_freeform_prompt
    done = _freeform_done(spec.out_path)
    remaining = [it for it in spec.items if (it["category"], it["item_id"]) not in done]
    if not remaining:
        return 0
    remaining, stopped = _apply_stop(spec, remaining)
    os.makedirs(os.path.dirname(spec.out_path) or ".", exist_ok=True)
    tok = AutoTokenizer.from_pretrained(spec.model)
    seed = spec.seeds[0] if spec.seeds else 42
    prompts = [format_freeform_prompt(it, spec.model_name, tok) for it in remaining]
    n = 0
    if _vllm_available():
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")  # CUDA may already be initialised in this process
        from vllm import LLM, SamplingParams
        llm = LLM(model=spec.model, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.85,
                  seed=0, enable_prefix_caching=True)
        params = SamplingParams(temperature=spec.temperature, max_tokens=spec.max_tokens, seed=seed)
        outs = llm.generate(prompts, params, use_tqdm=True)
        with open(spec.out_path, "a") as f_out:
            for it, o in zip(remaining, outs):
                f_out.write(_freeform_record(config, condition, it, o.outputs[0].text) + "\n"); n += 1
        if stopped:
            _exit_stopped(spec, n)
        return n
    print("[generate_freeform] vllm unavailable or no CUDA device, using the transformers fallback", flush=True)
    import torch
    from transformers import AutoModelForCausalLM
    device = pick_device()
    model = AutoModelForCausalLM.from_pretrained(spec.model, torch_dtype=pick_dtype(device)).to(device).eval()
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    torch.manual_seed(seed)
    with open(spec.out_path, "a") as f_out:
        for bi in range(0, len(remaining), 32):
            chunk = remaining[bi: bi + 32]
            enc = tok(prompts[bi: bi + 32], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            with torch.no_grad():
                out = model.generate(**enc, do_sample=spec.temperature > 0, temperature=max(spec.temperature, 1e-5),
                                     max_new_tokens=spec.max_tokens, pad_token_id=tok.pad_token_id)
            gen = out[:, enc["input_ids"].shape[1]:]
            for it, g in zip(chunk, gen):
                f_out.write(_freeform_record(config, condition, it, tok.decode(g, skip_special_tokens=True)) + "\n"); n += 1
            f_out.flush()
    if stopped:
        _exit_stopped(spec, n)
    return n
