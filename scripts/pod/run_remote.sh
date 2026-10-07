#!/usr/bin/env bash
# Launch a command on the pod, detached, logging to /workspace/logs/<name>.log. Survives SSH disconnect.
#   bash scripts/pod/run_remote.sh <name> '<command run from the repo dir on the pod>'
#   bash scripts/pod/run_remote.sh tail <name>       # show the last 40 log lines
set -euo pipefail; . "$(dirname "$0")/_common.sh"
NAME="$1"; shift
if [ "$NAME" = "tail" ]; then rssh "tail -n 40 /workspace/logs/$1.log"; exit 0; fi
CMD="$*"
case "$CMD" in *session.sh*) plan="${CMD##*session.sh }"; save_state LAST_PLAN "${plan%% *}";; esac
ssh_vars
# -n: no stdin; nohup+setsid+disown: the job outlives this SSH session; the session closes as soon as LAUNCHED is printed
ssh -n -i "$KEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p "$PORT" root@"$IP" \
  "mkdir -p /workspace/logs; cd $REMOTE_DIR; export HF_HOME=/workspace/hf-cache KDBIAS_BACKEND=cuda VLLM_WORKER_MULTIPROC_METHOD=spawn; \
   nohup setsid bash -c '$CMD' > /workspace/logs/$NAME.log 2>&1 < /dev/null & disown; echo LAUNCHED $NAME"
