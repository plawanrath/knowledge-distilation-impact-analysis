#!/usr/bin/env bash
# Runs ON the pod (via run_remote.sh or an SSH session). Idempotent and fast on a resumed pod: pip cache and
# the model cache live on the volume, the GPU rehearsal slice runs once per repo state (results/bootstrap_ok).
# Installs the CUDA requirements into the template's system Python, uses the synced Hugging Face token, pins and
# caches the models, then runs the smoke gate: fast tests plus the training/inference/parity slice of the
# rehearsal on the real GPU (vLLM path, bf16). Prints BOOTSTRAP_DONE only if every gate passed; BOOTSTRAP_FAILED otherwise.
set -euo pipefail
cd "${REMOTE_DIR:-/workspace/kdbias}"
set -a; [ -f .env ] && . ./.env; set +a
export HF_HOME=/workspace/hf-cache KDBIAS_BACKEND=cuda VLLM_WORKER_MULTIPROC_METHOD=spawn KDBIAS_DEVICE=cuda TOKENIZERS_PARALLELISM=false PIP_CACHE_DIR=/workspace/pip-cache
mkdir -p "$PIP_CACHE_DIR" "$HF_HOME" results
trap 'echo BOOTSTRAP_FAILED' ERR
if ! python3 -c "import vllm, peft, accelerate" 2>/dev/null; then
  pip install --break-system-packages -q --cache-dir "$PIP_CACHE_DIR" -r scripts/env/requirements.txt
  grep -v '^torch' scripts/env/requirements-cuda.txt | grep -v '^#' | xargs pip install --break-system-packages -q --cache-dir "$PIP_CACHE_DIR"
fi
pip install --break-system-packages -q --cache-dir "$PIP_CACHE_DIR" -e . --no-deps
python3 - <<'PY'
import torch, vllm, peft, transformers, accelerate
assert torch.cuda.is_available(), "no CUDA device visible to torch"
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))
print("vllm", vllm.__version__, "peft", peft.__version__, "transformers", transformers.__version__, "accelerate", accelerate.__version__)
PY
{ echo "# Frozen from the pod's system interpreter by bootstrap_pod.sh, $(python3 --version). Record, not an install target."; pip freeze 2>/dev/null | grep -v -E '^-e |file://'; } > scripts/env/requirements.lock.linux-x86_64.txt
echo "[bootstrap] wrote scripts/env/requirements.lock.linux-x86_64.txt ($(grep -vc '^#' scripts/env/requirements.lock.linux-x86_64.txt) packages)"
[ -f "$HF_HOME/token" ] && echo "[bootstrap] Hugging Face token found at $HF_HOME/token (synced from the local hf login)" || echo "[bootstrap] warning: no HF token; gated models (Gemma-2) will fail to download"
if [ -f scripts/env/models.lock.txt ] && cmp -s scripts/env/models.lock.txt "$HF_HOME/.kdbias_models_lock" 2>/dev/null; then
  echo "[bootstrap] models already pinned and cached (lock unchanged)"
else
  if [ -f scripts/env/models.lock.txt ]; then python3 scripts/env/pin_models.py --from-lock; else python3 scripts/env/pin_models.py; fi
  cp scripts/env/models.lock.txt "$HF_HOME/.kdbias_models_lock" 2>/dev/null || true
fi
python3 -m pytest -q -m "not slow and not mlx" -p no:cacheprovider --ignore=tests/test_pod_scripts.py   # the stub-CLI selftest is a laptop test
if [ -f results/bootstrap_ok ]; then
  echo "[bootstrap] GPU rehearsal slice already passed on this volume ($(cat results/bootstrap_ok)); skipping"
else
  KDBIAS_REHEARSAL_MODEL=HuggingFaceTB/SmolLM2-135M-Instruct python3 -m pytest -q -m rehearsal -k "sft or inference or parity" -p no:cacheprovider
  date -u +%FT%TZ > results/bootstrap_ok
fi
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
df -h /workspace | tail -1
echo BOOTSTRAP_DONE
