#!/usr/bin/env bash
# Create (once) a network volume and an H100 pod on the PyTorch template, wait for SSH, arm the on-pod guard.
#   bash scripts/pod/launch_pod.sh            # uses .env / .env.pod; override POD_GPU, POD_DC_PREF, POD_HOURS, GUARD_MIN_BALANCE via env
# After a pod is lost (balance, wall clock, provider), use scripts/pod/resume.sh instead: it reuses the volume.
set -euo pipefail; . "$(dirname "$0")/_common.sh"
runpodctl ssh list-keys | grep -q '"name"' || { echo "register an SSH key first: runpodctl ssh add-key --key-file ~/.ssh/id_ed25519.pub"; exit 1; }
if [ -n "${POD_ID:-}" ]; then echo "a pod is already recorded in .env.pod ($POD_ID); run stop_pod.sh or resume.sh"; exit 1; fi
if [ -z "${POD_DC:-}" ]; then POD_DC="$(pick_dc "$POD_GPU")"; fi
if [ -n "${VOLUME_ID:-}" ] && [ "${VOLUME_DC:-}" != "$POD_DC" ]; then
  echo "existing volume $VOLUME_ID is in ${VOLUME_DC:-?}, but stock for $POD_GPU is in $POD_DC; use resume.sh (picks a GPU in the volume's DC) or delete the volume"; exit 1
fi
if [ -z "${VOLUME_ID:-}" ]; then
  VOL_OUT="$(runpodctl network-volume create --name "$POD_NAME-vol" --size "$POD_VOLUME_GB" --data-center-id "$POD_DC" 2>&1)" || { echo "volume create failed: $VOL_OUT"; exit 1; }
  VOLUME_ID="$(printf '%s' "$VOL_OUT" | json_field id)"; [ -n "$VOLUME_ID" ] || { echo "volume create returned no id: $VOL_OUT"; exit 1; }
  save_state VOLUME_ID "$VOLUME_ID"; save_state VOLUME_DC "$POD_DC"; echo "volume $VOLUME_ID in $POD_DC"
fi
POD_ID="$(pod_create "$POD_GPU" "$POD_DC" "$VOLUME_ID")"
[ -n "$POD_ID" ] || { echo "pod create returned no id"; exit 1; }
save_state POD_ID "$POD_ID"; save_state POD_STARTED "$(date -u +%Y-%m-%dT%H:%M:%SZ)"; save_state POD_GPU_USED "$POD_GPU"
echo "pod $POD_ID in $POD_DC ($POD_GPU, $POD_TEMPLATE); guard: delete after $POD_HOURS h or below \$$GUARD_MIN_BALANCE balance"
ssh_vars; echo "ssh -i $KEY -p $PORT root@$IP"
rssh 'nvidia-smi -L; python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"; df -h /workspace | tail -1'
arm_guard
