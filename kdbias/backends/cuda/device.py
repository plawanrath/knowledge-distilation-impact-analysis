"""Device selection for the torch backend.

The module is named for its production target (an NVIDIA GPU), but every code path also runs on
MPS or CPU so the whole pod sequence can be rehearsed on a laptop with tiny models before any GPU
is rented. bf16 is used only on CUDA; other devices run float32. KDBIAS_DEVICE=cpu|mps|cuda forces
a device (tests use cpu for determinism)."""
from __future__ import annotations

import os


def pick_device() -> str:
    import torch
    forced = os.environ.get("KDBIAS_DEVICE")
    if forced:
        return forced
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(device: str):
    import torch
    return torch.bfloat16 if device == "cuda" else torch.float32


def device_label(device: str) -> str:
    import torch
    if device == "cuda":
        return torch.cuda.get_device_name(0)
    return f"{device} ({torch.__version__})"
