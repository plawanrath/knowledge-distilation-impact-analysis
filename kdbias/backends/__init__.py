"""Training and generation backends behind one interface: `mlx` (reference) and `cuda` (H100)."""
from .base import Generator, Trainer, TrainSpec, GenSpec, get_backend, resolve_backend_name  # noqa: F401
