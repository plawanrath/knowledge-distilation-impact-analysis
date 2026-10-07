"""Train one distillation or SFT configuration on the selected backend.

Examples:
  python scripts/train_kd.py --student models/students/smollm2-1.7b-instruct-bf16 --student-name smollm2-1.7b-instruct \
      --method response --teacher-name mistral-7b-instruct-v0.3 --corpus mistral-7b-instruct-v0.3 \
      --out models/distilled_cuda/smollm2-1.7b-instruct-response-mistral-7b-instruct-v0.3 --backend cuda
  python scripts/train_kd.py --student HuggingFaceTB/SmolLM2-360M-Instruct --student-name smollm2-360m-instruct \
      --method logit --teacher HuggingFaceTB/SmolLM2-1.7B-Instruct --teacher-name smollm2-1.7b-instruct \
      --corpus alpaca --out models/matched_logit/smollm2-360m-from-1.7b --backend cuda
`--corpus` accepts 'alpaca', a teacher name (its response set), or a jsonl path.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kdbias.backends import TrainSpec, get_backend, resolve_backend_name  # noqa: E402
from kdbias.data.corpora import ALPACA, TEACHER_RESPONSES  # noqa: E402


def resolve_corpus(name: str) -> str:
    if name == "alpaca":
        return ALPACA
    return TEACHER_RESPONSES.get(name, name)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student", required=True)
    ap.add_argument("--student-name", required=True)
    ap.add_argument("--method", required=True, choices=["sft", "response", "logit", "combined", "dpo", "anchor"])
    ap.add_argument("--anchor-corpus", default=None, help="anchor: jsonl of {instruction, input, response} prompts (reference answers)")
    ap.add_argument("--anchor-lambda", type=float, default=0.5)
    ap.add_argument("--teacher", default=None, help="path or HF id (logit, combined)")
    ap.add_argument("--teacher-name", default="none")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", default=None, help="mlx, cuda, or auto (default)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--micro-batch", type=int, default=int(os.environ.get("KDBIAS_MICRO_BATCH", "16")), help="per-step batch; KDBIAS_MICRO_BATCH env overrides the default (use 8 for logit-KD with 100k-vocab teachers)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--variant", default=None, help="arm label stored in records and meta")
    ap.add_argument("--allow-tokenizer-mismatch", action="store_true", help="legacy cross-tokenizer logit KD")
    ap.add_argument("--ckpt-every", type=int, default=100, help="optimizer steps between step-level checkpoints (torch backend)")
    ap.add_argument("--stop-after-steps", type=int, default=None, help="debug: checkpoint and exit 3 after this optimizer step")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    spec = TrainSpec(student=a.student, student_name=a.student_name, corpus=resolve_corpus(a.corpus),
                     out_dir=a.out, method=a.method, teacher=a.teacher, teacher_name=a.teacher_name,
                     epochs=a.epochs, batch_size=a.batch_size, micro_batch=a.micro_batch, lr=a.lr,
                     max_length=a.max_length, seed=a.seed, variant=a.variant, ckpt_every=a.ckpt_every,
                     anchor_corpus=a.anchor_corpus, anchor_lambda=a.anchor_lambda,
                     extra={"allow_tokenizer_mismatch": a.allow_tokenizer_mismatch, "stop_after_steps": a.stop_after_steps})
    spec.validate()
    meta_path = os.path.join(a.out, "distillation_meta.json")
    if os.path.exists(meta_path):
        print(f"[train] {a.out}: already complete ({meta_path})")
        return 0
    if a.dry_run:
        print(json.dumps({"backend": resolve_backend_name(a.backend) if a.backend != "none" else None,
                          "spec": spec.__dict__}, indent=2, default=str))
        return 0
    if resolve_backend_name(a.backend) == "cuda":
        from kdbias.backends.cuda.checkpoint import install_signal_handlers
        install_signal_handlers()   # SIGTERM -> checkpoint at the next optimizer boundary, exit 3
    backend = get_backend(a.backend)
    out = backend.train(spec)
    print(f"[train] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
