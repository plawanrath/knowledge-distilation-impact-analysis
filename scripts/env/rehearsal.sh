#!/usr/bin/env bash
# Rehearse every pod command on this machine with tiny models (no GPU rental). Green here means the
# scripts, schemas, resume logic and scoring all work; only the vLLM path and bf16 numerics wait for the pod.
#   bash scripts/env/rehearsal.sh            # full rehearsal (about four minutes on an M-series Mac)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO"
PY=".venv/bin/python"; [ -x "$PY" ] || PY="venv/bin/python"; [ -x "$PY" ] || PY="python3"
export KDBIAS_DEVICE="${KDBIAS_DEVICE:-cpu}"
"$PY" -m pytest -q -m "not slow and not mlx and not rehearsal" -p no:cacheprovider
"$PY" -m pytest -q -m rehearsal -p no:cacheprovider -s "$@"
bash scripts/pod/selftest.sh
echo "REHEARSAL_OK"
