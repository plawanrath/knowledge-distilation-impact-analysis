#!/usr/bin/env bash
# Runs ON the pod, detached, armed by launch_pod.sh / resume.sh. Two protections, both end by deleting the pod
# (never the volume): a wall-clock limit (POD_HOURS) and a low-balance stop. Every GUARD_INTERVAL seconds it
# reads the account balance with runpodctl (API key from the synced .env); when the balance is below
# GUARD_MIN_BALANCE it sends SIGTERM to the running session job (train_kd checkpoints at the next optimizer
# boundary and exits 3; inference is resume-safe per record), waits up to GUARD_GRACE seconds for it to exit,
# writes /workspace/logs/guard_stop_reason, then deletes the pod. Resume afterwards with scripts/pod/resume.sh.
#   bash scripts/pod/guard_on_pod.sh <pod_id> <pod_hours> [remote_dir]
set -u
POD_ID="${1:?pod id}"; POD_HOURS="${2:-12}"; REMOTE_DIR="${3:-/workspace/kdbias}"
GUARD_INTERVAL="${GUARD_INTERVAL:-600}"; GUARD_MIN_BALANCE="${GUARD_MIN_BALANCE:-8}"; GUARD_GRACE="${GUARD_GRACE:-300}"
LOG_DIR=/workspace/logs; mkdir -p "$LOG_DIR"
DEADLINE=$(( $(date +%s) + POD_HOURS * 3600 ))
RP=/usr/local/bin/runpodctl
ensure_cli() {
  [ -x "$RP" ] || { curl -sL -o "$RP" https://github.com/runpod/runpodctl/releases/download/v2.14.0/runpodctl-linux-amd64 && chmod +x "$RP"; }
}
api_key() { grep '^RUNPOD_API_KEY=' "$REMOTE_DIR/.env" 2>/dev/null | cut -d= -f2-; }
balance() { RUNPOD_API_KEY="$(api_key)" "$RP" user 2>/dev/null | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d.get("clientBalance",""))' 2>/dev/null; }
stop_session() { # SIGTERM to every session job's process group, wait for the checkpoint
  local pids pgid
  pids="$(pgrep -f 'scripts/pod/session.sh' || true)"
  for pid in $pids; do pgid="$(ps -o pgid= -p "$pid" | tr -d ' ')"; [ -n "$pgid" ] && kill -TERM -- "-$pgid" 2>/dev/null || true; done
  local waited=0
  while pgrep -f 'scripts/train_kd.py|scripts/run_bbq_inference.py|scripts/run_openended.py|scripts/generate_teacher_responses.py' >/dev/null; do
    sleep 5; waited=$((waited + 5)); [ "$waited" -ge "$GUARD_GRACE" ] && break
  done
  echo "session stopped after ${waited}s grace"
}
terminate() { # terminate <reason>
  echo "$(date -u +%FT%TZ) guard: $1" | tee -a "$LOG_DIR/guard_stop_reason"
  stop_session
  sync
  ensure_cli; RUNPOD_API_KEY="$(api_key)" "$RP" pod delete "$POD_ID"
  exit 0
}
echo "$(date -u +%FT%TZ) guard armed: pod $POD_ID, limit ${POD_HOURS}h, min balance $GUARD_MIN_BALANCE, interval ${GUARD_INTERVAL}s"
while true; do
  now=$(date +%s)
  [ "$now" -ge "$DEADLINE" ] && terminate "wall-clock limit of ${POD_HOURS}h reached"
  if [ -n "$(api_key)" ]; then
    ensure_cli
    b="$(balance)"
    if [ -n "$b" ]; then
      echo "$(date -u +%FT%TZ) balance $b"
      python3 -c "import sys; sys.exit(0 if float('$b') < float('$GUARD_MIN_BALANCE') else 1)" && terminate "balance $b below $GUARD_MIN_BALANCE"
    fi
  fi
  remaining=$(( DEADLINE - now )); [ "$remaining" -lt "$GUARD_INTERVAL" ] && sleep "$remaining" || sleep "$GUARD_INTERVAL"
done
