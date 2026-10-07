"""Per-condition evaluation of how knowledge distillation changes refusal and stereotype behavior in small instruction-tuned language models.

Layout: parse (answer-letter cascade), prompts (chat-template rendering), metrics and stats
(aggregate estimators), data (BBQ, training corpora, ARC probe), records (inference JSONL schema),
analysis (per-configuration scoring and intervention criteria), backends (MLX reference path and
CUDA path behind one interface). Heavy libraries (mlx, torch, vllm) are imported lazily inside
functions so the package imports on any machine.
"""
__version__ = "0.2.0"
