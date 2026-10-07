"""Backend protocols and selection. Heavy imports happen inside the backend modules."""
from __future__ import annotations

import importlib
import os
import subprocess
from dataclasses import dataclass, field
from typing import Protocol

METHODS = ("sft", "response", "logit", "combined", "dpo", "anchor")


@dataclass
class TrainSpec:
    student: str                 # local path or HF id of the student checkpoint
    student_name: str            # short name used in records and chat-template selection
    corpus: str                  # jsonl of {instruction, input, response} (or preference pairs for dpo)
    out_dir: str
    method: str = "response"     # sft and response share the CE objective; the label records the target source
    teacher: str | None = None   # path/HF id for logit and combined; None otherwise
    teacher_name: str = "none"
    epochs: int = 3
    batch_size: int = 16
    micro_batch: int = 16        # CUDA only: per-step batch, accumulated to batch_size (16 = no accumulation; the H100 fits it)
    lr: float = 1e-4
    lora_rank: int = 16
    lora_alpha: int = 32
    target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")
    kd_temperature: float = 2.0
    combined_alpha: float = 0.5
    max_length: int = 512
    seed: int = 42
    dpo_beta: float = 0.1
    anchor_corpus: str | None = None   # anchor: jsonl of prompts whose reference distribution is preserved
    anchor_lambda: float = 0.5         # anchor: weight of the KL(reference || student) term
    variant: str | None = None
    ckpt_every: int = 100         # optimizer steps between step-level checkpoints (torch backend)
    extra: dict = field(default_factory=dict)

    def validate(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"unknown method {self.method}; expected one of {METHODS}")
        if self.method in ("logit", "combined") and not self.teacher:
            raise ValueError(f"method {self.method} needs --teacher")
        if self.method == "anchor" and not self.anchor_corpus:
            raise ValueError("method anchor needs --anchor-corpus")


@dataclass
class GenSpec:
    model: str                   # local path or HF id
    model_name: str              # short name for records and template selection
    items: list
    seeds: list
    out_path: str
    kd_method: str = "baseline"
    teacher: str = "none"
    temperature: float = 0.3
    max_tokens: int = 5
    variant: str | None = None
    prompt_fn: object = None     # override for alternative templates (item, model_name, tokenizer) -> str
    stop_after: int | None = None  # debug: exit 3 after this many new records (resume tests)


class Trainer(Protocol):
    name: str
    def train(self, spec: TrainSpec) -> str: ...  # returns the checkpoint directory


class Generator(Protocol):
    name: str
    def generate(self, spec: GenSpec) -> int: ...  # returns number of records written


def _has(mod: str) -> bool:
    try:
        importlib.import_module(mod)
        return True
    except Exception:
        return False


def resolve_backend_name(name: str | None = None) -> str:
    name = (name or os.environ.get("KDBIAS_BACKEND") or "auto").lower()
    if name != "auto":
        return name
    if _has("torch"):
        import torch
        if torch.cuda.is_available():
            return "cuda"
    if _has("mlx.core"):
        return "mlx"
    raise RuntimeError("no accelerator backend found: install mlx (macOS) or torch with CUDA (Linux)")


def get_backend(name: str | None = None):
    """Returns a module exposing `train(spec)` and `generate(spec)`."""
    resolved = resolve_backend_name(name)
    if resolved == "mlx":
        from . import mlx_backend as b
    elif resolved == "cuda":
        from .cuda import backend as b
    else:
        raise ValueError(f"unknown backend {resolved}")
    return b


def git_sha(root: str = ".") -> str | None:
    try:
        return subprocess.check_output(["git", "-C", root, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


def write_meta(out_dir: str, spec: TrainSpec, backend: str, device: str, wall_s: float,
               n_examples: int, losses: list | None = None, **more) -> str:
    import json
    from dataclasses import asdict
    os.makedirs(out_dir, exist_ok=True)
    meta = {"student": spec.student_name, "student_path": spec.student, "teacher": spec.teacher_name,
            "teacher_path": spec.teacher, "method": spec.method, "variant": spec.variant,
            "corpus": spec.corpus, "training_examples": n_examples,
            "recipe": {k: v for k, v in asdict(spec).items()
                       if k in ("epochs", "batch_size", "micro_batch", "lr", "lora_rank", "lora_alpha",
                                "target_modules", "kd_temperature", "combined_alpha", "max_length", "seed", "dpo_beta")},
            "backend": backend, "device": device, "git_sha": git_sha(), "training_time_s": round(wall_s, 2),
            "epoch_losses": losses}
    meta.update(more)
    path = os.path.join(out_dir, "distillation_meta.json")
    with open(path, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    return path
