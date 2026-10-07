#!/usr/bin/env bash
# Pull results (and optionally merged checkpoints) back from the pod.
#   bash scripts/pod/sync_down.sh            # results/ only
#   bash scripts/pod/sync_down.sh --models   # also models/ (large)
set -euo pipefail; . "$(dirname "$0")/_common.sh"; ssh_vars
RS="rsync -rltz -e \"ssh -i $KEY -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p $PORT\""
eval $RS root@"$IP":"$REMOTE_DIR/results/" "$REPO/results/"
eval $RS root@"$IP":"/workspace/logs/" "$REPO/logs/pod/"
eval $RS --include="requirements.lock.*" --exclude="*" root@"$IP":"$REMOTE_DIR/scripts/env/" "$REPO/scripts/env/"
[ "${1:-}" = "--models" ] && eval $RS root@"$IP":"$REMOTE_DIR/models/" "$REPO/models/"
echo "synced from $IP"
