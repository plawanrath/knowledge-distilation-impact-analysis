#!/usr/bin/env bash
# Resume after the pod was lost (balance ran out, wall-clock guard, provider eviction): the network volume keeps
# /workspace (repo, hf-cache, models/cuda, results, logs). Picks a GPU with stock in the volume's datacenter,
# creates a pod on the same volume, arms the guard, syncs incrementally, re-bootstraps (fast: pip cache and
# model cache live on the volume), then relaunches the last block (or the one given) which skips finished steps.
#   bash scripts/pod/resume.sh [plan]         # plan defaults to LAST_PLAN from .env.pod
set -euo pipefail; . "$(dirname "$0")/_common.sh"
PLAN="${1:-${LAST_PLAN:-}}"
[ -n "${VOLUME_ID:-}" ] && [ -n "${VOLUME_DC:-}" ] || { echo "no VOLUME_ID / VOLUME_DC in .env.pod: nothing to resume, use launch_pod.sh"; exit 1; }
if [ -n "${POD_ID:-}" ]; then
  if runpodctl pod get "$POD_ID" >/dev/null 2>&1; then echo "pod $POD_ID still exists; use run_remote.sh to relaunch a block, or stop_pod.sh first"; exit 1; fi
  echo "recorded pod $POD_ID is gone; creating a new one on volume $VOLUME_ID"; save_state POD_ID ""
fi
POD_GPU="$(pick_gpu_in_dc "$VOLUME_DC")" || { echo "no GPU with stock in $VOLUME_DC right now; retry later (the volume and its data are safe)"; exit 1; }
POD_ID="$(pod_create "$POD_GPU" "$VOLUME_DC" "$VOLUME_ID")"
[ -n "$POD_ID" ] || { echo "pod create returned no id"; exit 1; }
save_state POD_ID "$POD_ID"; save_state POD_STARTED "$(date -u +%Y-%m-%dT%H:%M:%SZ)"; save_state POD_GPU_USED "$POD_GPU"
echo "resumed on pod $POD_ID ($POD_GPU in $VOLUME_DC, volume $VOLUME_ID)"
arm_guard
bash "$(dirname "$0")/sync_up.sh"
rssh "mv -f /workspace/logs/bootstrap.log /workspace/logs/bootstrap_prev.log 2>/dev/null; true"   # the volume keeps the previous pod's DONE line
bash "$(dirname "$0")/run_remote.sh" bootstrap 'bash scripts/pod/bootstrap_pod.sh'
for i in $(seq 1 120); do   # wait for the bootstrap gate (fast on a resumed pod)
  line="$(rssh "tail -n 1 /workspace/logs/bootstrap.log" 2>/dev/null || true)"
  case "$line" in *BOOTSTRAP_DONE*) break;; *BOOTSTRAP_FAILED*) echo "bootstrap failed on the resumed pod; see run_remote.sh tail bootstrap"; exit 1;; esac
  sleep "${RESUME_POLL_S:-30}"
done
case "$line" in *BOOTSTRAP_DONE*) ;; *) echo "bootstrap did not finish in time; check run_remote.sh tail bootstrap"; exit 1;; esac
if [ -n "$PLAN" ]; then
  bash "$(dirname "$0")/run_remote.sh" "$PLAN" "bash scripts/pod/session.sh $PLAN"
  echo "relaunched block '$PLAN'; monitor with: bash scripts/pod/run_remote.sh tail $PLAN"
else
  echo "no plan given and no LAST_PLAN recorded; launch one with run_remote.sh <plan> 'bash scripts/pod/session.sh <plan>'"
fi
