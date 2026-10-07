"""Module-level backend interface for CUDA: train(spec), generate(spec)."""
from __future__ import annotations

from .generate import generate, generate_freeform  # noqa: F401
from .train import train  # noqa: F401

name = "cuda"
