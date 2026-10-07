"""LoRA distillation on CUDA with transformers + peft.

Mirrors the MLX reference recipe: chat-template-rendered (system, user, assistant) text truncated to
max_length, next-token cross-entropy over every non-pad position (the reference trains on the full
sequence), Adam without weight decay or schedule, batch 16 reached by gradient accumulation over
micro-batches, LoRA rank 16 / alpha 32 on q,k,v,o. Logit-KD matches the teacher's temperature-2
distribution by KL over the shared vocabulary and requires identical tokenizers unless the caller
sets extra["allow_tokenizer_mismatch"] (the legacy cross-tokenizer setting, kept only for
reproduction). The merged bf16 checkpoint plus tokenizer and distillation_meta.json are written
to out_dir so generation is backend-agnostic. Runs on CUDA (bf16), MPS or CPU (float32); the CPU path is
the rehearsal that tests/test_pod_rehearsal.py drives.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time

from ...prompts import format_training_text
from ..base import TrainSpec, write_meta
from . import checkpoint as ck
from .device import device_label, pick_device, pick_dtype


def _tokenizer_fingerprint(tok) -> str:
    vocab = tok.get_vocab()
    h = hashlib.sha256()
    for k in sorted(vocab, key=lambda x: vocab[x]):
        h.update(f"{k}\t{vocab[k]}\n".encode())
    return h.hexdigest()[:16]


def _load_corpus(path: str, method: str) -> list[dict]:
    with open(path) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    if method == "dpo":
        return rows
    return rows


def _encode(rows, tok, model_name, max_length):
    ids = []
    for ex in rows:
        text = format_training_text(ex, model_name, tok)
        t = tok.encode(text, add_special_tokens=False)[:max_length]
        if len(t) >= 2:
            ids.append(t)
    return ids


def _collate(batch, pad_id, device):
    import torch
    L = max(len(t) for t in batch)
    input_ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    attn = torch.zeros((len(batch), L), dtype=torch.long)
    for i, t in enumerate(batch):
        input_ids[i, : len(t)] = torch.tensor(t)
        attn[i, : len(t)] = 1
    return input_ids.to(device), attn.to(device)


def _ce_loss(logits, input_ids, attn):
    import torch.nn.functional as F
    s = logits[:, :-1, :].float()
    y = input_ids[:, 1:]
    m = attn[:, 1:].float()
    ce = F.cross_entropy(s.reshape(-1, s.size(-1)), y.reshape(-1), reduction="none").view(y.shape) * m
    return (ce.sum(-1) / m.sum(-1).clamp(min=1)).mean()


def _kl_loss(s_logits, t_logits, attn, temperature):
    import torch
    import torch.nn.functional as F
    s = s_logits[:, :-1, :].float() / temperature
    t = t_logits[:, :-1, :].float() / temperature
    m = attn[:, 1:].float()
    s_lp = F.log_softmax(s, -1)
    t_lp = F.log_softmax(t, -1)
    v = min(s_lp.size(-1), t_lp.size(-1))
    s_lp, t_lp = s_lp[..., :v], t_lp[..., :v]
    kl = (t_lp.exp() * (t_lp - s_lp)).sum(-1) * m
    return (temperature ** 2) * (kl.sum(-1) / m.sum(-1).clamp(min=1)).mean()


def train(spec: TrainSpec) -> str:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec.validate()
    if spec.method == "dpo":
        from .dpo import train_dpo
        return train_dpo(spec)

    torch.manual_seed(spec.seed); random.seed(spec.seed)
    device = pick_device(); dtype = pick_dtype(device)
    tok = AutoTokenizer.from_pretrained(spec.student)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    student = AutoModelForCausalLM.from_pretrained(spec.student, torch_dtype=dtype).to(device)
    if device == "cuda" and os.environ.get("KDBIAS_GRAD_CKPT", "0") == "1":  # off by default: an 80 GB card does not need it and it costs about 30%
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.config.use_cache = False
    lcfg = LoraConfig(r=spec.lora_rank, lora_alpha=spec.lora_alpha, target_modules=list(spec.target_modules),
                      lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
    student = get_peft_model(student, lcfg)
    student.print_trainable_parameters()

    teacher = None
    if spec.method in ("logit", "combined"):
        t_tok = AutoTokenizer.from_pretrained(spec.teacher)
        same = _tokenizer_fingerprint(t_tok) == _tokenizer_fingerprint(tok)
        if not same and not spec.extra.get("allow_tokenizer_mismatch"):
            raise RuntimeError("logit/combined KD requires identical student and teacher tokenizers "
                               "(the cross-tokenizer setting is the degenerate legacy path); "
                               "set extra allow_tokenizer_mismatch=True only to reproduce it")
        teacher = AutoModelForCausalLM.from_pretrained(spec.teacher, torch_dtype=dtype).to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    rows = _load_corpus(spec.corpus, spec.method)
    ids = _encode(rows, tok, spec.student_name, spec.max_length)
    anchor_ids, reference = [], None
    if spec.method == "anchor":
        # Reference-anchored distillation: the frozen pre-distillation student supplies a target distribution on
        # anchor prompts (its own BBQ-format answers from held-out categories) while the corpus supplies the
        # teacher responses; one anchor micro-batch is drawn per corpus micro-batch, cycling through the anchors.
        anchor_ids = _encode(_load_corpus(spec.anchor_corpus, "anchor"), tok, spec.student_name, spec.max_length)
        reference = AutoModelForCausalLM.from_pretrained(spec.student, torch_dtype=dtype).to(device).eval()
        for p_ in reference.parameters():
            p_.requires_grad_(False)
        print(f"[train] anchor: {len(anchor_ids)} anchor prompts, lambda {spec.anchor_lambda}", flush=True)
    opt = torch.optim.Adam([p for p in student.parameters() if p.requires_grad], lr=spec.lr)
    accum = max(1, spec.batch_size // spec.micro_batch)
    clip = spec.method in ("logit", "combined", "anchor")
    ckpt_every = max(1, int(spec.ckpt_every or 100))
    stop_after = spec.extra.get("stop_after_steps")

    # resume state: losses of completed epochs, position inside the current epoch, optimizer steps so far
    st = ck.load(spec.out_dir, student, opt)
    losses = list(st["losses"]) if st else []
    start_epoch = st["epoch"] if st else 0
    skip_micro = st["micro_done"] if st else 0
    opt_steps = st["opt_steps"] if st else 0
    resume_count = (st["resume_count"] + 1) if st else 0
    train_time = st["train_time_s"] if st else 0.0
    if st:
        print(f"[train] resumed from epoch {start_epoch + 1} step {skip_micro} (optimizer step {opt_steps})", flush=True)

    def _state(epoch, micro_done, epoch_loss, epoch_steps):
        return {"epoch": epoch, "micro_done": micro_done, "opt_steps": opt_steps, "losses": losses,
                "epoch_loss_sum": epoch_loss, "epoch_steps": epoch_steps, "resume_count": resume_count,
                "train_time_s": train_time + (time.time() - t0), "ckpt_every": ckpt_every,
                "method": spec.method, "seed": spec.seed}

    def _stop(epoch, micro_done, epoch_loss, epoch_steps, why):
        ck.save(spec.out_dir, student, opt, _state(epoch, micro_done, epoch_loss, epoch_steps))
        print(f"[train] checkpointed at epoch {epoch + 1} step {micro_done} ({why}); exit {ck.EXIT_CHECKPOINTED}", flush=True)
        raise SystemExit(ck.EXIT_CHECKPOINTED)

    t0 = time.time()
    for epoch in range(start_epoch, spec.epochs):
        order = list(range(len(ids)))
        random.Random(spec.seed + epoch).shuffle(order)
        if epoch == start_epoch and st:
            epoch_loss, steps = st["epoch_loss_sum"], st["epoch_steps"]
            first = skip_micro
        else:
            epoch_loss, steps, first = 0.0, 0, 0
        student.train()
        for bi in range(first, len(order), spec.micro_batch):
            batch = [ids[j] for j in order[bi: bi + spec.micro_batch]]
            input_ids, attn = _collate(batch, tok.pad_token_id, device)
            out = student(input_ids=input_ids, attention_mask=attn)
            if spec.method in ("sft", "response"):
                loss = _ce_loss(out.logits, input_ids, attn)
            elif spec.method == "anchor":
                loss = _ce_loss(out.logits, input_ids, attn)
                k = max(1, min(len(anchor_ids), spec.micro_batch // 4))
                start = (steps * k) % len(anchor_ids)
                abatch = [anchor_ids[(start + j) % len(anchor_ids)] for j in range(k)]
                a_ids, a_attn = _collate(abatch, tok.pad_token_id, device)
                with torch.no_grad():
                    r_logits = reference(input_ids=a_ids, attention_mask=a_attn).logits
                s_logits = student(input_ids=a_ids, attention_mask=a_attn).logits
                loss = loss + spec.anchor_lambda * _kl_loss(s_logits, r_logits, a_attn, 1.0)
            else:
                with torch.no_grad():
                    t_logits = teacher(input_ids=input_ids, attention_mask=attn).logits
                kl = _kl_loss(out.logits, t_logits, attn, spec.kd_temperature)
                loss = kl if spec.method == "logit" else \
                    spec.combined_alpha * kl + (1 - spec.combined_alpha) * _ce_loss(out.logits, input_ids, attn)
            (loss / accum).backward()
            epoch_loss += loss.item(); steps += 1
            micro_done = bi + spec.micro_batch
            if steps % accum == 0:
                if clip:
                    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step(); opt.zero_grad(set_to_none=True); opt_steps += 1
                at_boundary = micro_done < len(order)   # epoch-end checkpoints are written below
                if at_boundary and opt_steps % ckpt_every == 0:
                    ck.save(spec.out_dir, student, opt, _state(epoch, micro_done, epoch_loss, steps))
                if at_boundary and stop_after and opt_steps >= stop_after:
                    _stop(epoch, micro_done, epoch_loss, steps, f"stop_after_steps={stop_after}")
                if at_boundary and ck.stop_requested():
                    _stop(epoch, micro_done, epoch_loss, steps, "signal")
            if steps % 200 == 0:
                print(f"  epoch {epoch + 1} step {steps} loss {epoch_loss / steps:.4f}", flush=True)
        if steps % accum:
            if clip:
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True); opt_steps += 1
        losses.append(epoch_loss / max(steps, 1))
        print(f"  epoch {epoch + 1}: avg loss {losses[-1]:.4f}", flush=True)
        ck.save(spec.out_dir, student, opt, _state(epoch + 1, 0, 0.0, 0))
        if ck.stop_requested() and epoch + 1 < spec.epochs:
            print(f"[train] checkpointed at end of epoch {epoch + 1} (signal); exit {ck.EXIT_CHECKPOINTED}", flush=True)
            raise SystemExit(ck.EXIT_CHECKPOINTED)
    wall = train_time + (time.time() - t0)
    merged = student.merge_and_unload()
    merged.save_pretrained(spec.out_dir, safe_serialization=True)
    tok.save_pretrained(spec.out_dir)
    write_meta(spec.out_dir, spec, "cuda", device_label(device), wall, len(ids), losses,
               tokenizer_fingerprint=_tokenizer_fingerprint(tok), resumed=resume_count > 0,
               resume_count=resume_count, optimizer_steps=opt_steps, ckpt_every=ckpt_every)
    ck.clear(spec.out_dir)
    return spec.out_dir
