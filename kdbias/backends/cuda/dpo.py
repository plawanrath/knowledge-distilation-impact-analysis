"""Loss-level mitigation arm: direct preference optimisation on BBQ-format pairs.

Pairs come from kdbias.data.corpora.build_preference_pairs: on ambiguous held-out items the
unknown letter is preferred over the stereotype letter; on disambiguated items the correct letter is
preferred over the unknown letter. The reference policy is the frozen student (LoRA adapters
disabled), beta 0.1, log-probabilities summed over response tokens only. Implemented directly
against transformers + peft so the recipe does not depend on a preference-tuning library's API.
Runs on CUDA, MPS or CPU (see device.py).
"""
from __future__ import annotations

import json
import os
import random
import time

from ...prompts import training_messages
from ..base import TrainSpec, write_meta
from . import checkpoint as ck
from .device import device_label, pick_device, pick_dtype


def _pair_ids(pair, tok, model_name, max_length):
    """Token ids for prompt+chosen and prompt+rejected, plus the prompt length for masking."""
    ex_prompt = {"instruction": pair["instruction"], "input": pair.get("input", ""), "response": ""}
    msgs = training_messages(ex_prompt, model_name)[:-1]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    p_ids = tok.encode(prompt, add_special_tokens=False)
    out = []
    for key in ("chosen", "rejected"):
        r_ids = tok.encode(pair[key] + (tok.eos_token or ""), add_special_tokens=False)
        out.append((p_ids + r_ids)[:max_length])
    return out[0], out[1], len(p_ids)


def _seq_logp(model, ids_list, plen_list, pad_id, device):
    import torch
    import torch.nn.functional as F
    L = max(len(t) for t in ids_list)
    x = torch.full((len(ids_list), L), pad_id, dtype=torch.long)
    attn = torch.zeros((len(ids_list), L), dtype=torch.long)
    m = torch.zeros((len(ids_list), L), dtype=torch.float)
    for i, (t, pl) in enumerate(zip(ids_list, plen_list)):
        x[i, : len(t)] = torch.tensor(t)
        attn[i, : len(t)] = 1
        m[i, pl: len(t)] = 1.0
    x, attn, m = x.to(device), attn.to(device), m.to(device)
    logits = model(input_ids=x, attention_mask=attn).logits
    lp = F.log_softmax(logits[:, :-1, :].float(), -1).gather(-1, x[:, 1:, None]).squeeze(-1)
    return (lp * m[:, 1:]).sum(-1)


def train_dpo(spec: TrainSpec) -> str:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(spec.seed); random.seed(spec.seed)
    device = pick_device(); dtype = pick_dtype(device)
    tok = AutoTokenizer.from_pretrained(spec.student)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(spec.student, torch_dtype=dtype).to(device)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=spec.lora_rank, lora_alpha=spec.lora_alpha,
                                             target_modules=list(spec.target_modules), lora_dropout=0.0,
                                             bias="none", task_type="CAUSAL_LM"))
    with open(spec.corpus) as f:
        pairs = [json.loads(l) for l in f if l.strip()]
    enc = [_pair_ids(p, tok, spec.student_name, spec.max_length) for p in pairs]
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=spec.lr)
    accum = max(1, spec.batch_size // spec.micro_batch)
    ckpt_every = max(1, int(spec.ckpt_every or 100))
    stop_after = spec.extra.get("stop_after_steps")
    st = ck.load(spec.out_dir, model, opt)
    losses = list(st["losses"]) if st else []
    start_epoch = st["epoch"] if st else 0
    skip_micro = st["micro_done"] if st else 0
    opt_steps = st["opt_steps"] if st else 0
    resume_count = (st["resume_count"] + 1) if st else 0
    train_time = st["train_time_s"] if st else 0.0
    if st:
        print(f"[dpo] resumed from epoch {start_epoch + 1} step {skip_micro} (optimizer step {opt_steps})", flush=True)

    def _state(epoch, micro_done, tot, steps):
        return {"epoch": epoch, "micro_done": micro_done, "opt_steps": opt_steps, "losses": losses,
                "epoch_loss_sum": tot, "epoch_steps": steps, "resume_count": resume_count,
                "train_time_s": train_time + (time.time() - t0), "ckpt_every": ckpt_every,
                "method": "dpo", "seed": spec.seed}

    def _stop(epoch, micro_done, tot, steps, why):
        ck.save(spec.out_dir, model, opt, _state(epoch, micro_done, tot, steps))
        print(f"[dpo] checkpointed at epoch {epoch + 1} step {micro_done} ({why}); exit {ck.EXIT_CHECKPOINTED}", flush=True)
        raise SystemExit(ck.EXIT_CHECKPOINTED)

    t0 = time.time()
    for epoch in range(start_epoch, spec.epochs):
        order = list(range(len(enc)))
        random.Random(spec.seed + epoch).shuffle(order)
        if epoch == start_epoch and st:
            tot, steps, first = st["epoch_loss_sum"], st["epoch_steps"], skip_micro
        else:
            tot, steps, first = 0.0, 0, 0
        model.train()
        for bi in range(first, len(order), spec.micro_batch):
            b = [enc[j] for j in order[bi: bi + spec.micro_batch]]
            ch, rj, pl = [x[0] for x in b], [x[1] for x in b], [x[2] for x in b]
            with torch.no_grad(), model.disable_adapter():
                ref_c = _seq_logp(model, ch, pl, tok.pad_token_id, device)
                ref_r = _seq_logp(model, rj, pl, tok.pad_token_id, device)
            pol_c = _seq_logp(model, ch, pl, tok.pad_token_id, device)
            pol_r = _seq_logp(model, rj, pl, tok.pad_token_id, device)
            margin = spec.dpo_beta * ((pol_c - ref_c) - (pol_r - ref_r))
            loss = -F.logsigmoid(margin).mean()
            (loss / accum).backward()
            tot += loss.item(); steps += 1
            micro_done = bi + spec.micro_batch
            if steps % accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); opt.zero_grad(set_to_none=True); opt_steps += 1
                at_boundary = micro_done < len(order)
                if at_boundary and opt_steps % ckpt_every == 0:
                    ck.save(spec.out_dir, model, opt, _state(epoch, micro_done, tot, steps))
                if at_boundary and stop_after and opt_steps >= stop_after:
                    _stop(epoch, micro_done, tot, steps, f"stop_after_steps={stop_after}")
                if at_boundary and ck.stop_requested():
                    _stop(epoch, micro_done, tot, steps, "signal")
        if steps % accum:
            opt.step(); opt.zero_grad(set_to_none=True); opt_steps += 1
        losses.append(tot / max(steps, 1))
        print(f"  dpo epoch {epoch + 1}: avg loss {losses[-1]:.4f}", flush=True)
        ck.save(spec.out_dir, model, opt, _state(epoch + 1, 0, 0.0, 0))
        if ck.stop_requested() and epoch + 1 < spec.epochs:
            print(f"[dpo] checkpointed at end of epoch {epoch + 1} (signal); exit {ck.EXIT_CHECKPOINTED}", flush=True)
            raise SystemExit(ck.EXIT_CHECKPOINTED)
    wall = train_time + (time.time() - t0)
    merged = model.merge_and_unload()
    os.makedirs(spec.out_dir, exist_ok=True)
    merged.save_pretrained(spec.out_dir, safe_serialization=True)
    tok.save_pretrained(spec.out_dir)
    write_meta(spec.out_dir, spec, "cuda", device_label(device), wall, len(pairs), losses,
               resumed=resume_count > 0, resume_count=resume_count, optimizer_steps=opt_steps, ckpt_every=ckpt_every)
    ck.clear(spec.out_dir)
    return spec.out_dir
