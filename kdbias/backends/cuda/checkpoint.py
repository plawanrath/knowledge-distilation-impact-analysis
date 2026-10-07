"""Step-level checkpoints and graceful stop for the torch trainers.

A checkpoint lives under <out_dir>/ckpt/ and holds the LoRA adapter weights, the optimizer state,
the RNG states, and state.json (epoch, micro-steps consumed in that epoch, optimizer steps, loss
history). Saves are atomic: everything is written to <out_dir>/ckpt.tmp/ and renamed into place,
so a kill during a save leaves the previous checkpoint intact. On resume the trainer rebuilds the
same epoch order (seeded by seed + epoch), skips the consumed micro-batches, and continues; the
merged result is bit-for-bit the uninterrupted run on a deterministic device.

Graceful stop: install_signal_handlers() makes SIGTERM (and SIGINT) set a flag; the training loop
checkpoints at the next optimizer boundary and exits with code 3 (EXIT_CHECKPOINTED). The pod guard
sends SIGTERM when the account balance runs low, then waits for that exit before deleting the pod.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import signal
import time

EXIT_CHECKPOINTED = 3

_STOP = {"requested": False, "signal": None}


def install_signal_handlers() -> None:
    """Call early (before torch import) so a signal during model load is not fatal."""
    def _handler(signum, frame):
        _STOP["requested"] = True
        _STOP["signal"] = signum
        print(f"[checkpoint] signal {signum} received: will checkpoint at the next optimizer boundary", flush=True)
    for s in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(s, _handler)
        except (ValueError, OSError):  # not the main thread
            pass


def stop_requested() -> bool:
    return _STOP["requested"]


def request_stop() -> None:  # tests
    _STOP["requested"] = True


def ckpt_dir(out_dir: str) -> str:
    return os.path.join(out_dir, "ckpt")


def has_checkpoint(out_dir: str) -> bool:
    return os.path.exists(os.path.join(ckpt_dir(out_dir), "state.json"))


def rng_state() -> dict:
    import torch
    st = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: dict) -> None:
    import torch
    random.setstate(st["python"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def save(out_dir: str, peft_model, optimizer, state: dict) -> str:
    """Atomic checkpoint. `state` must be JSON-serialisable; the trainer owns its keys."""
    import torch
    final = ckpt_dir(out_dir)
    tmp = final + ".tmp"
    old = final + ".old"
    for d in (tmp, old):
        if os.path.exists(d):
            shutil.rmtree(d)
    os.makedirs(tmp, exist_ok=True)
    peft_model.save_pretrained(os.path.join(tmp, "adapter"), safe_serialization=True)
    torch.save(optimizer.state_dict(), os.path.join(tmp, "optimizer.pt"))
    torch.save(rng_state(), os.path.join(tmp, "rng.pt"))
    state = dict(state, saved_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    with open(os.path.join(tmp, "state.json"), "w") as f:
        json.dump(state, f, indent=2)
    if os.path.exists(final):
        os.rename(final, old)
    os.rename(tmp, final)
    if os.path.exists(old):
        shutil.rmtree(old)
    return final


def load(out_dir: str, peft_model, optimizer) -> dict | None:
    """Restore adapter, optimizer and RNG into the given objects; returns state.json or None."""
    import torch
    d = ckpt_dir(out_dir)
    sp = os.path.join(d, "state.json")
    if not os.path.exists(sp):
        return None
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    weights = load_file(os.path.join(d, "adapter", "adapter_model.safetensors"))
    set_peft_model_state_dict(peft_model, weights)
    optimizer.load_state_dict(torch.load(os.path.join(d, "optimizer.pt"), weights_only=False))
    set_rng_state(torch.load(os.path.join(d, "rng.pt"), weights_only=False))
    with open(sp) as f:
        return json.load(f)


def clear(out_dir: str) -> None:
    for suffix in ("", ".tmp", ".old"):
        d = ckpt_dir(out_dir) + suffix
        if os.path.exists(d):
            shutil.rmtree(d)
