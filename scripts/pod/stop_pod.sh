#!/usr/bin/env bash
# Remove the pod (stops billing for the GPU). The network volume and everything under /workspace persist.
#   bash scripts/pod/stop_pod.sh             # remove the pod
#   bash scripts/pod/stop_pod.sh --volume    # also delete the volume (irreversible)
set -euo pipefail; . "$(dirname "$0")/_common.sh"
runpodctl pod delete "$POD_ID" && save_state POD_ID "" && save_state POD_STARTED ""
[ "${1:-}" = "--volume" ] && runpodctl network-volume delete "$VOLUME_ID" && save_state VOLUME_ID ""
runpodctl pod list; runpodctl network-volume list
